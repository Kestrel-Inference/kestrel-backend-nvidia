#ifndef KESTREL_NVIDIA_NATIVE_QUANT_CUH
#define KESTREL_NVIDIA_NATIVE_QUANT_CUH

#include "native_quant.h"
#include "native_iq_tables.cuh"
#include "types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace kestrel_nvidia {

/* Device-side counterpart of native_quant_block_info (host-only header). */
__device__ __forceinline__ bool native_device_block_info(uint32_t kind,
                                                         uint32_t* out_elements,
                                                         uint32_t* out_bytes) {
    uint32_t elements = 0;
    uint32_t bytes = 0;
    switch (kind) {
        case KESTREL_QUANT_GGUF_Q4_0:
            elements = 32u;
            bytes = 18u;
            break;
        case KESTREL_QUANT_GGUF_Q4_1:
            elements = 32u;
            bytes = 20u;
            break;
        case KESTREL_QUANT_GGUF_Q5_0:
            elements = 32u;
            bytes = 22u;
            break;
        case KESTREL_QUANT_GGUF_Q5_1:
            elements = 32u;
            bytes = 24u;
            break;
        case KESTREL_QUANT_GGUF_Q8_0:
            elements = 32u;
            bytes = 34u;
            break;
        case KESTREL_QUANT_GGUF_Q8_1:
            elements = 32u;
            bytes = 36u;
            break;
        case KESTREL_QUANT_GGUF_Q2_K:
            elements = 256u;
            bytes = 84u;
            break;
        case KESTREL_QUANT_GGUF_Q3_K:
            elements = 256u;
            bytes = 110u;
            break;
        case KESTREL_QUANT_GGUF_Q4_K:
            elements = 256u;
            bytes = 144u;
            break;
        case KESTREL_QUANT_GGUF_Q5_K:
            elements = 256u;
            bytes = 176u;
            break;
        case KESTREL_QUANT_GGUF_Q6_K:
            elements = 256u;
            bytes = 210u;
            break;
        case KESTREL_QUANT_GGUF_Q8_K:
            elements = 256u;
            bytes = 292u;
            break;
        case KESTREL_QUANT_GGUF_IQ4_NL:
            elements = 32u;
            bytes = 18u;
            break;
        case KESTREL_QUANT_GGUF_IQ4_XS:
            elements = 256u;
            bytes = 136u;
            break;
        case KESTREL_QUANT_GGUF_IQ3_XXS:
            elements = 256u;
            bytes = 98u;
            break;
        case KESTREL_QUANT_GGUF_IQ3_S:
            elements = 256u;
            bytes = 110u;
            break;
        case KESTREL_QUANT_GGUF_IQ2_XXS:
            elements = 256u;
            bytes = 66u;
            break;
        case KESTREL_QUANT_GGUF_IQ2_XS:
            elements = 256u;
            bytes = 74u;
            break;
        case KESTREL_QUANT_GGUF_IQ2_S:
            elements = 256u;
            bytes = 82u;
            break;
        case KESTREL_QUANT_GGUF_IQ1_S:
            elements = 256u;
            bytes = 66u;
            break;
        case KESTREL_QUANT_GGUF_IQ1_M:
            elements = 256u;
            bytes = 56u;
            break;
        case KESTREL_QUANT_MXFP4:
            elements = 32u;
            bytes = 17u;
            break;
        case KESTREL_QUANT_MXFP8_E4M3:
        case KESTREL_QUANT_MXFP8_E5M2:
            elements = 32u;
            bytes = 33u;
            break;
        default:
            return false;
    }
    if (out_elements != nullptr) {
        *out_elements = elements;
    }
    if (out_bytes != nullptr) {
        *out_bytes = bytes;
    }
    return true;
}

__device__ __forceinline__ bool native_device_is_quant_kind(uint32_t kind) {
    uint32_t elements = 0;
    uint32_t bytes = 0;
    return native_device_block_info(kind, &elements, &bytes);
}

__device__ __forceinline__ bool native_device_is_nvfp4_kind(uint32_t kind) {
    return kind == KESTREL_QUANT_NVFP4;
}

/* True for raw GGUF/MX block kinds and NVFP4 (all decoded by
 * native_weight_at). Pool scale-pointer logic must use the raw-block predicate
 * above because NVFP4 carries separate E4M3 scale bytes. */
__device__ __forceinline__ bool native_device_is_weight_codec(uint32_t kind) {
    return native_device_is_quant_kind(kind) || native_device_is_nvfp4_kind(kind);
}

__device__ __forceinline__ float native_f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ float native_f16_at(const uint8_t* bytes,
                                               uint32_t offset) {
    const uint16_t bits =
        static_cast<uint16_t>(bytes[offset]) |
        (static_cast<uint16_t>(bytes[offset + 1u]) << 8u);
    return native_f16_bits_to_f32(bits);
}

__device__ __forceinline__ uint32_t native_u32_le(const uint8_t* bytes,
                                                  uint32_t offset) {
    return static_cast<uint32_t>(bytes[offset]) |
           (static_cast<uint32_t>(bytes[offset + 1u]) << 8u) |
           (static_cast<uint32_t>(bytes[offset + 2u]) << 16u) |
           (static_cast<uint32_t>(bytes[offset + 3u]) << 24u);
}

__device__ __forceinline__ float native_f32_le(const uint8_t* bytes,
                                               uint32_t offset) {
    return __uint_as_float(native_u32_le(bytes, offset));
}

/* OCP MX shared E8M0 scale decode: 0xFF -> NaN, 0x00 -> 2^-127, otherwise
 * 2^(code - 127), preserving the exact reference bit pattern. */
__device__ __forceinline__ float native_decode_e8m0(uint8_t code) {
    if (code == 0xFFu) {
        return __uint_as_float(0x7fc00000u);
    }
    if (code == 0x00u) {
        return __uint_as_float(0x00400000u);
    }
    return __uint_as_float(static_cast<uint32_t>(code) << 23u);
}

__device__ __forceinline__ float native_decode_e2m1(uint8_t code) {
    // High bytes of the eight positive binary16 magnitudes. PRMT selects
    // a byte in registers, avoiding a dynamically indexed local array.
    const unsigned high = __byte_perm(0x3e3c3800u, 0x46444240u, code & 7u);
    const unsigned sign = static_cast<unsigned>(code & 8u) << 12u;
    return __half2float(__ushort_as_half(
        static_cast<unsigned short>(sign | ((high & 255u) << 8u))));
}

// Expand four nibbles in one PRMT lookup. Each E2M1 magnitude has an
// exact binary16 representation with a zero low byte. Keep the sign of zero.
__device__ __forceinline__ void native_e2m1_quad(unsigned packed, float* values) {
    const unsigned abs = __byte_perm(0x3e3c3800u, 0x46444240u, packed & 0x7777u);
    const unsigned signs = __byte_perm(0u, 0x80808080u, (packed >> 1u) & 0x4444u);
    const unsigned high = abs | signs;
    const unsigned lo = __byte_perm(0u, high, 0x5040u);
    const unsigned hi = __byte_perm(0u, high, 0x7060u);
    const float2 a = __half22float2(__halves2half2(
        __ushort_as_half(static_cast<unsigned short>(lo)),
        __ushort_as_half(static_cast<unsigned short>(lo >> 16u))));
    const float2 b = __half22float2(__halves2half2(
        __ushort_as_half(static_cast<unsigned short>(hi)),
        __ushort_as_half(static_cast<unsigned short>(hi >> 16u))));
    values[0] = a.x;
    values[1] = a.y;
    values[2] = b.x;
    values[3] = b.y;
}

__device__ __forceinline__ float native_decode_e4m3(uint8_t byte) {
    const uint32_t sign = static_cast<uint32_t>(byte & 0x80u) << 24u;
    const uint32_t bits = byte & 127u;
    // E4M3FN subnormals are integer multiples of 2^-9. Preserve signed
    // zero and the two NaN encodings used by the canonical codec.
    const uint32_t magnitude = bits < 8u
        ? __float_as_uint(static_cast<float>(bits) * 0x1p-9f)
        : (bits == 127u ? 0x7fc00000u : (120u << 23u) + (bits << 20u));
    return __uint_as_float(sign | magnitude);
}

__device__ __forceinline__ float native_decode_e5m2(uint8_t byte) {
    const uint32_t sign = static_cast<uint32_t>(byte & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(byte) >> 2u) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(byte) & 0x03u;
    if (exp == 0u) {
        if (frac == 0u) {
            return __uint_as_float(sign);
        }
        uint32_t mantissa = frac;
        int32_t unbiased_exp = -14; /* 1 - bias(15) */
        while ((mantissa & 0x04u) == 0u) {
            mantissa <<= 1u;
            --unbiased_exp;
        }
        const uint32_t exp_bits =
            static_cast<uint32_t>(unbiased_exp + 127) << 23u;
        const uint32_t frac_bits = (mantissa & 0x03u) << 21u;
        return __uint_as_float(sign | exp_bits | frac_bits);
    }
    if (exp == 0x1Fu) {
        if (frac == 0u) {
            return __uint_as_float(sign | 0x7f800000u);
        }
        const uint32_t payload = frac << 21u;
        return __uint_as_float(sign | 0x7fc00000u | payload);
    }
    const int32_t unbiased_exp = static_cast<int32_t>(exp) - 15;
    const uint32_t exp_bits =
        static_cast<uint32_t>(unbiased_exp + 127) << 23u;
    const uint32_t frac_bits = frac << 21u;
    return __uint_as_float(sign | exp_bits | frac_bits);
}

__device__ __forceinline__ float native_iq4nl_value(uint32_t index) {
    const float table[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
        1.0f,    13.0f,   25.0f,  38.0f,  53.0f,  69.0f,  89.0f,  113.0f,
    };
    return table[index & 0x0Fu];
}

__device__ __forceinline__ int32_t native_q3_k_scale(const uint8_t* scales,
                                                     uint32_t index) {
    uint32_t packed = 0;
    if (index < 4u) {
        packed = (static_cast<uint32_t>(scales[index]) & 0x0Fu) |
                 ((static_cast<uint32_t>(scales[index + 8u]) & 0x03u) << 4u);
    } else if (index < 8u) {
        packed = (static_cast<uint32_t>(scales[index]) & 0x0Fu) |
                 (((static_cast<uint32_t>(scales[index + 4u]) >> 2u) & 0x03u)
                  << 4u);
    } else if (index < 12u) {
        packed = (static_cast<uint32_t>(scales[index - 8u]) >> 4u) |
                 (((static_cast<uint32_t>(scales[index]) >> 4u) & 0x03u)
                  << 4u);
    } else {
        packed = (static_cast<uint32_t>(scales[index - 8u]) >> 4u) |
                 (((static_cast<uint32_t>(scales[index - 4u]) >> 6u) & 0x03u)
                  << 4u);
    }
    return static_cast<int32_t>(packed) - 32;
}

__device__ __forceinline__ void native_scale_min_k4(uint32_t index,
                                                    const uint8_t* scales,
                                                    uint8_t* out_scale,
                                                    uint8_t* out_min) {
    if (index < 4u) {
        *out_scale = scales[index] & 0x3Fu;
        *out_min = scales[index + 4u] & 0x3Fu;
    } else {
        const uint8_t scale =
            static_cast<uint8_t>(
                (scales[index + 4u] & 0x0Fu) |
                ((scales[index - 4u] >> 6u) << 4u));
        const uint8_t min =
            static_cast<uint8_t>(
                (scales[index + 4u] >> 4u) |
                ((scales[index] >> 6u) << 4u));
        *out_scale = scale;
        *out_min = min;
    }
}

__device__ __forceinline__ uint16_t native_u16_le(const uint8_t* bytes,
                                                  uint32_t offset) {
    return static_cast<uint16_t>(
        static_cast<uint32_t>(bytes[offset]) |
        (static_cast<uint32_t>(bytes[offset + 1u]) << 8u));
}

__device__ __forceinline__ uint8_t native_iq_low_byte_u64(uint64_t grid,
                                                          uint32_t lane) {
    return static_cast<uint8_t>((grid >> (8u * lane)) & 0xFFu);
}

__device__ __forceinline__ uint8_t native_iq_low_byte_u32(uint32_t grid,
                                                          uint32_t lane) {
    return static_cast<uint8_t>((grid >> (8u * lane)) & 0xFFu);
}

__device__ __forceinline__ float native_iq_signed_byte(uint8_t value) {
    return static_cast<float>(static_cast<int8_t>(value));
}

__device__ __forceinline__ float native_iq_signed_value(float db,
                                                        uint8_t grid_byte,
                                                        bool negative) {
    const float value = db * static_cast<float>(grid_byte);
    return negative ? -value : value;
}

__device__ __forceinline__ float native_iq1_delta(bool negative) {
    return negative ? -0.125f : 0.125f;
}

__device__ __forceinline__ float native_decode_iq2_xxs_element(
    const uint8_t* block, uint32_t index) {
    const uint32_t group = index >> 5u;
    const uint32_t within = index & 31u;
    const uint32_t l = within >> 3u;
    const uint32_t j = within & 7u;
    const uint32_t base = 2u + 8u * group;
    const uint32_t grid_bytes = native_u32_le(block, base);
    const uint32_t signs_and_scale = native_u32_le(block, base + 4u);
    const float d = native_f16_at(block, 0u);
    const float db =
        d * (0.5f + static_cast<float>(signs_and_scale >> 28u)) * 0.25f;
    const uint32_t grid_index = (grid_bytes >> (8u * l)) & 0xFFu;
    const uint8_t signs = iq_tables::KSIGNS_IQ2XS[
        (signs_and_scale >> (7u * l)) & 127u];
    const uint64_t grid = iq_tables::IQ2XXS_GRID[grid_index];
    const uint8_t grid_byte = native_iq_low_byte_u64(grid, j);
    return native_iq_signed_value(db, grid_byte, (signs & (1u << j)) != 0u);
}

__device__ __forceinline__ float native_decode_iq2_xs_element(
    const uint8_t* block, uint32_t index) {
    const uint32_t group = index >> 5u;
    const uint32_t within = index & 31u;
    const uint32_t l = within >> 3u;
    const uint32_t j = within & 7u;
    const float d = native_f16_at(block, 0u);
    const uint8_t scale = block[66u + group];
    const float db_low =
        d * (0.5f + static_cast<float>(scale & 0x0Fu)) * 0.25f;
    const float db_high =
        d * (0.5f + static_cast<float>(scale >> 4u)) * 0.25f;
    const float db = (l < 2u) ? db_low : db_high;
    const uint32_t packed =
        native_u16_le(block, 2u + 8u * group + 2u * l);
    const uint32_t grid_index = packed & 511u;
    const uint8_t signs = iq_tables::KSIGNS_IQ2XS[packed >> 9u];
    const uint64_t grid = iq_tables::IQ2XS_GRID[grid_index];
    const uint8_t grid_byte = native_iq_low_byte_u64(grid, j);
    return native_iq_signed_value(db, grid_byte, (signs & (1u << j)) != 0u);
}

__device__ __forceinline__ float native_decode_iq2_s_element(
    const uint8_t* block, uint32_t index) {
    const uint32_t group = index >> 5u;
    const uint32_t within = index & 31u;
    const uint32_t l = within >> 3u;
    const uint32_t j = within & 7u;
    const float d = native_f16_at(block, 0u);
    const uint8_t scale = block[74u + group];
    const float db_low =
        d * (0.5f + static_cast<float>(scale & 0x0Fu)) * 0.25f;
    const float db_high =
        d * (0.5f + static_cast<float>(scale >> 4u)) * 0.25f;
    const float db = (l < 2u) ? db_low : db_high;
    const uint32_t qh = static_cast<uint32_t>(block[66u + group]);
    const uint32_t grid_index =
        static_cast<uint32_t>(block[2u + 4u * group + l]) |
        ((qh << (8u - 2u * l)) & 0x300u);
    const uint8_t sign_byte = block[34u + 4u * group + l];
    const uint64_t grid = iq_tables::IQ2S_GRID[grid_index];
    const uint8_t grid_byte = native_iq_low_byte_u64(grid, j);
    return native_iq_signed_value(db, grid_byte,
                                  (sign_byte & (1u << j)) != 0u);
}

__device__ __forceinline__ float native_decode_iq3_xxs_element(
    const uint8_t* block, uint32_t index) {
    const uint32_t group = index >> 5u;
    const uint32_t within = index & 31u;
    const uint32_t l = within >> 3u;
    const uint32_t j = within & 7u;
    const uint32_t aux = native_u32_le(block, 66u + 4u * group);
    const float d = native_f16_at(block, 0u);
    const float db = d * (0.5f + static_cast<float>(aux >> 28u)) * 0.5f;
    const uint8_t signs = iq_tables::KSIGNS_IQ2XS[
        (aux >> (7u * l)) & 127u];
    const uint32_t qs_offset = 2u + 8u * group + 2u * l + (j >> 2u);
    const uint32_t grid_index = static_cast<uint32_t>(block[qs_offset]);
    const uint32_t grid = iq_tables::IQ3XXS_GRID[grid_index];
    const uint8_t grid_byte = native_iq_low_byte_u32(grid, j & 3u);
    return native_iq_signed_value(db, grid_byte, (signs & (1u << j)) != 0u);
}

__device__ __forceinline__ float native_decode_iq3_s_element(
    const uint8_t* block, uint32_t index) {
    const uint32_t group = index >> 5u;
    const uint32_t within = index & 31u;
    const uint32_t l = within >> 3u;
    const uint32_t j = within & 7u;
    const uint32_t pair = group >> 1u;
    const uint32_t half = group & 1u;
    const float d = native_f16_at(block, 0u);
    const uint8_t scale = block[106u + pair];
    const uint32_t scale_factor =
        half == 0u ? (1u + 2u * static_cast<uint32_t>(scale & 0x0Fu))
                   : (1u + 2u * static_cast<uint32_t>(scale >> 4u));
    const float db = d * static_cast<float>(scale_factor);
    const uint32_t qh = static_cast<uint32_t>(block[66u + 2u * pair + half]);
    const uint32_t qs_base = 2u + 16u * pair + 8u * half;
    const uint32_t sign_byte = block[74u + 8u * pair + 4u * half + l];
    uint32_t grid_index = 0u;
    uint32_t grid_lane = 0u;
    if (j < 4u) {
        grid_index =
            static_cast<uint32_t>(block[qs_base + 2u * l]) |
            ((qh << (8u - 2u * l)) & 0x100u);
        grid_lane = j;
    } else {
        grid_index =
            static_cast<uint32_t>(block[qs_base + 2u * l + 1u]) |
            ((qh << (7u - 2u * l)) & 0x100u);
        grid_lane = j - 4u;
    }
    const uint32_t grid = iq_tables::IQ3S_GRID[grid_index];
    const uint8_t grid_byte = native_iq_low_byte_u32(grid, grid_lane);
    return native_iq_signed_value(db, grid_byte,
                                  (sign_byte & (1u << j)) != 0u);
}

__device__ __forceinline__ float native_decode_iq1_s_element(
    const uint8_t* block, uint32_t index) {
    const uint32_t group = index >> 5u;
    const uint32_t within = index & 31u;
    const uint32_t l = within >> 3u;
    const uint32_t j = within & 7u;
    const float d = native_f16_at(block, 0u);
    const uint32_t qh = native_u16_le(block, 34u + 2u * group);
    const float dl =
        d * static_cast<float>(2u * ((qh >> 12u) & 7u) + 1u);
    const float delta = native_iq1_delta((qh & 0x8000u) != 0u);
    const uint32_t grid_index =
        static_cast<uint32_t>(block[2u + 4u * group + l]) |
        (((qh >> (3u * l)) & 7u) << 8u);
    const uint64_t grid = iq_tables::IQ1S_GRID[grid_index];
    const uint8_t grid_byte = native_iq_low_byte_u64(grid, j);
    return dl * (native_iq_signed_byte(grid_byte) + delta);
}

__device__ __forceinline__ float native_decode_iq1_m_element(
    const uint8_t* block, uint32_t index) {
    const uint32_t group = index >> 5u;
    const uint32_t within = index & 31u;
    const uint32_t l = within >> 3u;
    const uint32_t j = within & 7u;
    const uint32_t sc0 = native_u16_le(block, 48u);
    const uint32_t sc1 = native_u16_le(block, 50u);
    const uint32_t sc2 = native_u16_le(block, 52u);
    const uint32_t sc3 = native_u16_le(block, 54u);
    const uint32_t scale_bits =
        ((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) |
         ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u)) &
        0xFFFFu;
    const float d =
        native_f16_bits_to_f32(static_cast<uint16_t>(scale_bits));
    const uint32_t sc_word = native_u16_le(block, 48u + 2u * (group / 2u));
    const uint32_t shift = 6u * (group & 1u);
    const float dl1 =
        d * static_cast<float>(2u * ((sc_word >> shift) & 7u) + 1u);
    const float dl2 =
        d * static_cast<float>(2u * ((sc_word >> (shift + 3u)) & 7u) + 1u);
    const float dl = (l < 2u) ? dl1 : dl2;
    const uint32_t qh_offset = 32u + 2u * group;
    const uint32_t qh_byte = static_cast<uint32_t>(block[qh_offset + (l >> 1u)]);
    const uint32_t high_bits =
        (l & 1u) != 0u ? ((qh_byte << 4u) & 0x700u)
                       : ((qh_byte << 8u) & 0x700u);
    const uint32_t grid_index =
        static_cast<uint32_t>(block[4u * group + l]) | high_bits;
    const bool negative_delta =
        (l & 1u) != 0u ? ((qh_byte & 0x80u) != 0u)
                       : ((qh_byte & 0x08u) != 0u);
    const uint64_t grid = iq_tables::IQ1S_GRID[grid_index];
    const uint8_t grid_byte = native_iq_low_byte_u64(grid, j);
    return dl * (native_iq_signed_byte(grid_byte) +
                 native_iq1_delta(negative_delta));
}

/* Decodes one element `index` of a native raw block without materializing the
 * full block or matrix. Formulas mirror kestrel-weights gguf_quant/mx exactly. */
__device__ __forceinline__ float native_decode_element(uint32_t kind,
                                                       const uint8_t* block,
                                                       uint32_t index) {
    switch (kind) {
        case KESTREL_QUANT_GGUF_Q4_0: {
            const float d = native_f16_at(block, 0);
            const uint8_t byte = block[2u + (index & 15u)];
            const uint32_t nibble =
                (index < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
            const int32_t value = static_cast<int32_t>(nibble) - 8;
            return d * static_cast<float>(value);
        }
        case KESTREL_QUANT_GGUF_Q4_1: {
            const float d = native_f16_at(block, 0);
            const float m = native_f16_at(block, 2);
            const uint8_t byte = block[4u + (index & 15u)];
            const uint32_t nibble =
                (index < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
            return d * static_cast<float>(nibble) + m;
        }
        case KESTREL_QUANT_GGUF_Q5_0: {
            const float d = native_f16_at(block, 0);
            const uint32_t qh = native_u32_le(block, 2);
            const uint32_t j = index & 15u;
            const uint8_t byte = block[6u + j];
            int32_t value = 0;
            if (index < 16u) {
                const uint32_t high = ((qh >> j) & 1u) << 4u;
                value = static_cast<int32_t>(
                            (static_cast<uint32_t>(byte) & 0x0Fu) | high) -
                        16;
            } else {
                const uint32_t high = ((qh >> (j + 16u)) & 1u) << 4u;
                value = static_cast<int32_t>(
                            (static_cast<uint32_t>(byte) >> 4u) | high) -
                        16;
            }
            return d * static_cast<float>(value);
        }
        case KESTREL_QUANT_GGUF_Q5_1: {
            const float d = native_f16_at(block, 0);
            const float m = native_f16_at(block, 2);
            const uint32_t qh = native_u32_le(block, 4);
            const uint32_t j = index & 15u;
            const uint8_t byte = block[8u + j];
            uint32_t value = 0;
            if (index < 16u) {
                const uint32_t high = ((qh >> j) & 1u) << 4u;
                value =
                    (static_cast<uint32_t>(byte) & 0x0Fu) | high;
            } else {
                const uint32_t high = ((qh >> (j + 16u)) & 1u) << 4u;
                value = (static_cast<uint32_t>(byte) >> 4u) | high;
            }
            return d * static_cast<float>(value) + m;
        }
        case KESTREL_QUANT_GGUF_Q8_0: {
            const float d = native_f16_at(block, 0);
            return d * static_cast<float>(
                           static_cast<int8_t>(block[2u + index]));
        }
        case KESTREL_QUANT_GGUF_Q8_1: {
            const float d = native_f16_at(block, 0);
            return d * static_cast<float>(
                           static_cast<int8_t>(block[4u + index]));
        }
        case KESTREL_QUANT_GGUF_Q2_K: {
            const uint32_t half = index >> 7u;
            const uint32_t within = index & 127u;
            const uint32_t quarter = within >> 5u;
            const uint32_t l = within & 31u;
            const uint8_t* scales = block;
            const uint8_t* qs = block + 16u;
            const float d = native_f16_at(block, 80);
            const float dmin = native_f16_at(block, 82);
            const uint32_t scale_index =
                8u * half + (l >> 4u) + 2u * quarter;
            const uint8_t scale = scales[scale_index];
            const float dl = d * static_cast<float>(scale & 0x0Fu);
            const float ml = dmin * static_cast<float>(scale >> 4u);
            const uint8_t q = qs[32u * half + l];
            const uint32_t value = (q >> (2u * quarter)) & 0x03u;
            return dl * static_cast<float>(value) - ml;
        }
        case KESTREL_QUANT_GGUF_Q3_K: {
            const uint32_t half = index >> 7u;
            const uint32_t within = index & 127u;
            const uint32_t group = within >> 5u;
            const uint32_t l = within & 31u;
            const uint8_t* hmask = block;
            const uint8_t* qs = block + 32u;
            const uint8_t* scales = block + 96u;
            const float d = native_f16_at(block, 108);
            const uint32_t mask = 1u << (4u * half + group);
            const uint32_t shift = 2u * group;
            const uint8_t q = qs[32u * half + l];
            const uint32_t scale_index =
                8u * half + 2u * group + (l >> 4u);
            const float dl =
                d * static_cast<float>(
                        native_q3_k_scale(scales, scale_index));
            const int32_t low_bits =
                static_cast<int32_t>((q >> shift) & 0x03u);
            const int32_t high_bit =
                ((hmask[l] & mask) != 0u) ? 0 : 4;
            return dl * static_cast<float>(low_bits - high_bit);
        }
        case KESTREL_QUANT_GGUF_Q4_K: {
            const uint32_t group = index >> 6u;
            const uint32_t within = index & 63u;
            const uint32_t l = within & 31u;
            const bool low_half = within < 32u;
            const uint8_t* scales = block + 4u;
            const uint8_t* qs = block + 16u;
            const float d = native_f16_at(block, 0);
            const float dmin = native_f16_at(block, 2);
            const uint32_t scale_index =
                2u * group + (low_half ? 0u : 1u);
            uint8_t scale = 0;
            uint8_t min = 0;
            native_scale_min_k4(scale_index, scales, &scale, &min);
            const float dl = d * static_cast<float>(scale);
            const float ml = dmin * static_cast<float>(min);
            const uint8_t q = qs[group * 32u + l];
            const uint32_t nibble =
                low_half ? (q & 0x0Fu) : (q >> 4u);
            return dl * static_cast<float>(nibble) - ml;
        }
        case KESTREL_QUANT_GGUF_Q5_K: {
            const uint32_t group = index >> 6u;
            const uint32_t within = index & 63u;
            const uint32_t l = within & 31u;
            const bool low_half = within < 32u;
            const uint8_t* scales = block + 4u;
            const uint8_t* qh = block + 16u;
            const uint8_t* qs = block + 48u;
            const float d = native_f16_at(block, 0);
            const float dmin = native_f16_at(block, 2);
            const uint32_t scale_index =
                2u * group + (low_half ? 0u : 1u);
            uint8_t scale = 0;
            uint8_t min = 0;
            native_scale_min_k4(scale_index, scales, &scale, &min);
            const float dl = d * static_cast<float>(scale);
            const float ml = dmin * static_cast<float>(min);
            const uint32_t qh_bit =
                low_half ? (1u << (2u * group))
                         : (1u << (2u * group + 1u));
            const uint32_t extra =
                (qh[l] & static_cast<uint8_t>(qh_bit)) != 0u ? 16u : 0u;
            const uint8_t q = qs[group * 32u + l];
            const uint32_t nibble =
                low_half ? (q & 0x0Fu) : (q >> 4u);
            const uint32_t value = nibble + extra;
            return dl * static_cast<float>(value) - ml;
        }
        case KESTREL_QUANT_GGUF_Q6_K: {
            const uint32_t half = index >> 7u;
            const uint32_t within = index & 127u;
            const uint32_t quarter = within >> 5u;
            const uint32_t l = within & 31u;
            const uint8_t* ql = block;
            const uint8_t* qh = block + 128u;
            const int8_t* scales =
                reinterpret_cast<const int8_t*>(block + 192u);
            const float d = native_f16_at(block, 208);
            const uint8_t qh_byte = qh[32u * half + l];
            const uint8_t low_byte =
                ql[64u * half + l + (quarter & 1u) * 32u];
            const uint32_t nibble =
                (quarter < 2u) ? (low_byte & 0x0Fu)
                               : (low_byte >> 4u);
            const uint32_t high_bits =
                (static_cast<uint32_t>(qh_byte) >> (2u * quarter)) & 0x03u;
            const int32_t quant =
                static_cast<int32_t>(nibble | (high_bits << 4u)) - 32;
            const int32_t scale = static_cast<int32_t>(
                scales[8u * half + (l >> 4u) + 2u * quarter]);
            return (d * static_cast<float>(scale)) *
                   static_cast<float>(quant);
        }
        case KESTREL_QUANT_GGUF_Q8_K: {
            const float d = native_f32_le(block, 0);
            return d * static_cast<float>(
                           static_cast<int8_t>(block[4u + index]));
        }
        case KESTREL_QUANT_GGUF_IQ4_NL: {
            const float d = native_f16_at(block, 0);
            const uint8_t byte = block[2u + (index & 15u)];
            const uint32_t nibble =
                (index < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
            return d * native_iq4nl_value(nibble);
        }
        case KESTREL_QUANT_GGUF_IQ4_XS: {
            const uint32_t subblock = index >> 5u;
            const uint32_t within = index & 31u;
            const uint32_t j = within & 15u;
            const float d = native_f16_at(block, 0);
            const uint16_t scales_h =
                static_cast<uint16_t>(block[2]) |
                (static_cast<uint16_t>(block[3]) << 8u);
            const uint8_t* scales_l = block + 4u;
            const uint32_t low =
                (scales_l[subblock / 2u] >> (4u * (subblock % 2u))) & 0x0Fu;
            const uint32_t high =
                (static_cast<uint32_t>(scales_h) >> (2u * subblock)) & 0x03u;
            const int32_t ls =
                static_cast<int32_t>(low | (high << 4u));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t byte =
                block[8u + subblock * 16u + j];
            const uint32_t nibble =
                (within < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
            return dl * native_iq4nl_value(nibble);
        }
        case KESTREL_QUANT_GGUF_IQ3_XXS:
            return native_decode_iq3_xxs_element(block, index);
        case KESTREL_QUANT_GGUF_IQ3_S:
            return native_decode_iq3_s_element(block, index);
        case KESTREL_QUANT_GGUF_IQ2_XXS:
            return native_decode_iq2_xxs_element(block, index);
        case KESTREL_QUANT_GGUF_IQ2_XS:
            return native_decode_iq2_xs_element(block, index);
        case KESTREL_QUANT_GGUF_IQ2_S:
            return native_decode_iq2_s_element(block, index);
        case KESTREL_QUANT_GGUF_IQ1_S:
            return native_decode_iq1_s_element(block, index);
        case KESTREL_QUANT_GGUF_IQ1_M:
            return native_decode_iq1_m_element(block, index);
        case KESTREL_QUANT_MXFP4: {
            const float scale = native_decode_e8m0(block[0]);
            const uint8_t byte = block[1u + (index >> 1u)];
            const uint32_t nibble =
                (index & 1u) != 0u ? (byte >> 4u) : (byte & 0x0Fu);
            return native_decode_e2m1(static_cast<uint8_t>(nibble)) * scale;
        }
        case KESTREL_QUANT_MXFP8_E4M3: {
            const float scale = native_decode_e8m0(block[0]);
            return native_decode_e4m3(block[1u + index]) * scale;
        }
        case KESTREL_QUANT_MXFP8_E5M2: {
            const float scale = native_decode_e8m0(block[0]);
            return native_decode_e5m2(block[1u + index]) * scale;
        }
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ float native_nvfp4_weight_at(const WeightDesc& weight,
                                                        uint64_t row,
                                                        uint64_t col,
                                                        uint64_t cols) {
    const uint64_t code_row_bytes = cols / 2u;
    const uint64_t groups_per_row = cols / 16u;
    const uint8_t* codes = weight.qdata + row * code_row_bytes;
    const uint8_t byte = codes[col / 2u];
    const uint32_t nibble = ((col & 1u) != 0u) ? (byte >> 4u) : (byte & 0x0Fu);
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(weight.scales) +
                            row * groups_per_row;
    const float group_scale = native_decode_e4m3(scales[col / 16u]);
    return (native_decode_e2m1(static_cast<uint8_t>(nibble)) * group_scale) *
           weight.global_scale;
}

/* Reads one logical element of a native raw-block or NVFP4 weight matrix.
 * `cols` is the logical matrix column count (divisible by the format block
 * elements, or by 16 for NVFP4). */
__device__ __forceinline__ float native_weight_at(const WeightDesc& weight,
                                                  uint64_t row,
                                                  uint64_t col,
                                                  uint64_t cols) {
    if (weight.kind == KESTREL_QUANT_NVFP4) {
        return native_nvfp4_weight_at(weight, row, col, cols);
    }
    uint32_t block_elements = 0;
    uint32_t block_bytes = 0;
    if (!native_device_block_info(weight.kind, &block_elements,
                                  &block_bytes)) {
        return 0.0f;
    }
    uint64_t blocks_per_row = 0;
    uint64_t block_index = 0;
    uint32_t element_index = 0;
    if (block_elements == 32u) {
        blocks_per_row = cols >> 5u;
        block_index = col >> 5u;
        element_index = static_cast<uint32_t>(col & 31ull);
    } else {
        blocks_per_row = cols >> 8u;
        block_index = col >> 8u;
        element_index = static_cast<uint32_t>(col & 255ull);
    }
    const uint8_t* row_base =
        weight.qdata +
        row * blocks_per_row * static_cast<uint64_t>(block_bytes);
    const uint8_t* block =
        row_base + block_index * static_cast<uint64_t>(block_bytes);
    return native_decode_element(weight.kind, block, element_index);
}

/* Decodes one entire native block into `out[block_elements]`. */
__device__ __forceinline__ void native_decode_block(uint32_t kind,
                                                    const uint8_t* block,
                                                    float* out) {
    uint32_t block_elements = 0;
    uint32_t block_bytes = 0;
    if (!native_device_block_info(kind, &block_elements, &block_bytes)) {
        return;
    }
    for (uint32_t index = 0; index < block_elements; ++index) {
        out[index] = native_decode_element(kind, block, index);
    }
}

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_NATIVE_QUANT_CUH */