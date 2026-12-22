#include "kernels.h"
#include "kernels_fp4.h"

#include "kernels_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace kestrel_nvidia {
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define KESTREL_FP4_MMA_DEVICE 1
#else
#define KESTREL_FP4_MMA_DEVICE 0
#endif

constexpr int kFp4BlockM = 64;
constexpr int kFp4BlockN = 64;
constexpr int kFp4BlockK = 128;
constexpr int kFp4Threads = 256;
constexpr int kFp4Warps = kFp4Threads / 32;
constexpr int kFp4CodeStride = kFp4BlockK / 2 + 16; /* 80 bytes: 16 aligned */
constexpr int kFp4ScaleStride = kFp4BlockK / 16;    /* 8 bytes */

constexpr float kFp4ActivationTargetMaxScale = 256.0f;

/* One 64x128 K-stage for A, and for B either one matrix (down / generic
 * GEMM) or gate+up (fused Qwen4 gate_up). The extra 16-byte padding on every
 * 80-byte code row makes 32-bit shared fragment loads bank-conflict free
 * (row stride = 20 banks; g*20 mod 32 covers eight distinct banks and the four
 * lane K-offsets cover the other four). */
struct alignas(16) Fp4SharedStage {
    alignas(16) uint8_t a_codes[kFp4BlockM][kFp4CodeStride];
    alignas(16) uint8_t b_codes[2][kFp4BlockN][kFp4CodeStride];
    alignas(8) uint8_t a_scales[kFp4BlockM][kFp4ScaleStride];
    alignas(8) uint8_t b_scales[2][kFp4BlockN][kFp4ScaleStride];
};

static_assert(sizeof(Fp4SharedStage) == 16896, "unexpected FP4 stage size");
static_assert(alignof(Fp4SharedStage) == 16, "FP4 stage alignment");

/* 128-row stage variant: two 16-row MMA tiles per warp (32 rows per warp,
 * 4 M warps x 2 N warps). Used for expert groups whose assignment count
 * amortizes a 128-row tile, halving weight re-reads relative to 64 rows. */
constexpr int kFp4BlockM128 = 128;
struct alignas(16) Fp4SharedStage128 {
    alignas(16) uint8_t a_codes[kFp4BlockM128][kFp4CodeStride];
    alignas(16) uint8_t b_codes[2][kFp4BlockN][kFp4CodeStride];
    alignas(8) uint8_t a_scales[kFp4BlockM128][kFp4ScaleStride];
    alignas(8) uint8_t b_scales[2][kFp4BlockN][kFp4ScaleStride];
};

static_assert(sizeof(Fp4SharedStage128) == 22528,
              "unexpected FP4 128-row stage size");
static_assert(alignof(Fp4SharedStage128) == 16,
              "FP4 128-row stage alignment");

/* 256-row stage variant: eight M warps x two N warps (512 threads), each warp
 * covering two 16-row MMA tiles. Halves weight re-reads again relative to the
 * 128-row tile and uses dynamic shared memory (2 stages = 67584 bytes). */
constexpr int kFp4BlockM256 = 256;
constexpr int kFp4Threads256 = 512;
struct alignas(16) Fp4SharedStage256 {
    alignas(16) uint8_t a_codes[kFp4BlockM256][kFp4CodeStride];
    alignas(16) uint8_t b_codes[2][kFp4BlockN][kFp4CodeStride];
    alignas(8) uint8_t a_scales[kFp4BlockM256][kFp4ScaleStride];
    alignas(8) uint8_t b_scales[2][kFp4BlockN][kFp4ScaleStride];
};

static_assert(sizeof(Fp4SharedStage256) == 33792,
              "unexpected FP4 256-row stage size");
static_assert(alignof(Fp4SharedStage256) == 16,
              "FP4 256-row stage alignment");

/* 128x128 gate_up stage: 128 A rows and gate+up B rows for 128 output
 * columns (2 x 128 rows). 512 threads (4 M warps x 4 N warps), dynamic
 * shared memory (2 stages = 67584 bytes). */
constexpr int kFp4BlockN128 = 128;
constexpr int kFp4ThreadsGu128 = 512;
struct alignas(16) Fp4SharedStageGu128 {
    alignas(16) uint8_t a_codes[kFp4BlockM128][kFp4CodeStride];
    alignas(16) uint8_t b_codes[2][kFp4BlockN128][kFp4CodeStride];
    alignas(8) uint8_t a_scales[kFp4BlockM128][kFp4ScaleStride];
    alignas(8) uint8_t b_scales[2][kFp4BlockN128][kFp4ScaleStride];
};

static_assert(sizeof(Fp4SharedStageGu128) == 33792,
              "unexpected FP4 gate_up 128x128 stage size");
static_assert(alignof(Fp4SharedStageGu128) == 16,
              "FP4 gate_up 128x128 stage alignment");

/* 128x128 down stage: 128 A rows and 128 B rows (single matrix). Same size
 * as Fp4SharedStage128, so two stages still fit in 48 KiB static shared. */
struct alignas(16) Fp4SharedStageDown128 {
    alignas(16) uint8_t a_codes[kFp4BlockM128][kFp4CodeStride];
    alignas(16) uint8_t b_codes[128][kFp4CodeStride];
    alignas(8) uint8_t a_scales[kFp4BlockM128][kFp4ScaleStride];
    alignas(8) uint8_t b_scales[128][kFp4ScaleStride];
};

static_assert(sizeof(Fp4SharedStageDown128) == 22528,
              "unexpected FP4 down 128 stage size");
static_assert(alignof(Fp4SharedStageDown128) == 16,
              "FP4 down 128 stage alignment");

__device__ __forceinline__ uint32_t fp4_shared_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void fp4_cp_async_16(void* dst, const void* src,
                                                bool valid,
                                                const void* safe_src) {
    const uint32_t dst_addr = fp4_shared_addr(dst);
    const void* src_ptr = valid ? src : safe_src;
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :
        : "r"(dst_addr), "l"(src_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void fp4_cp_async_8(void* dst, const void* src,
                                               bool valid,
                                               const void* safe_src) {
    const uint32_t dst_addr = fp4_shared_addr(dst);
    const void* src_ptr = valid ? src : safe_src;
    const int src_bytes = valid ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :
        : "r"(dst_addr), "l"(src_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void fp4_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void fp4_cp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

/* Hardware block-scaled NVFP4 MMA (sm_120a / sm_120f, PTX 8.8+).
 * A: 4 x b32 (32 e2m1), B: 2 x b32 (16 e2m1), C/D: 4 x f32,
 * scale-A/B: one b32 of four UE4M3 bytes each; byte-id and thread-id
 * selectors are zero. The fragment and scale layouts are verified in the
 * standalone conformance probe and match PTX ISA 9.x / CUTLASS SM120. */
__device__ __forceinline__ void fp4_mma_m16n8k64(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if KESTREL_FP4_MMA_DEVICE
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
        "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(static_cast<uint16_t>(0)),
          "h"(static_cast<uint16_t>(0)), "r"(sfb),
          "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void fp4_ldmatrix_x4(uint32_t d[4],
                                                 uint32_t addr) {
#if KESTREL_FP4_MMA_DEVICE
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(addr));
#else
    (void)d; (void)addr;
#endif
}

__device__ __forceinline__ void fp4_ldmatrix_x2(uint32_t& d0, uint32_t& d1,
                                                uint32_t addr) {
#if KESTREL_FP4_MMA_DEVICE
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(d0), "=r"(d1)
        : "r"(addr));
#else
    (void)d0; (void)d1; (void)addr;
#endif
}

#if KESTREL_FP4_MMA_DEVICE
__device__ __forceinline__ uint8_t fp4_f32_to_e4m3(float value) {
    uint16_t packed = 0;
    asm("{ .reg .b16 t;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\n"
        "  mov.b16 %0, t; }\n"
        : "=h"(packed)
        : "f"(value), "f"(0.0f));
    return static_cast<uint8_t>(packed);
}

__device__ __forceinline__ uint8_t fp4_pack_e2m1x2(float lo, float hi) {
    uint16_t packed = 0;
    asm("{ .reg .b8 t;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n"
        "  mov.b16 %0, {t, 0}; }\n"
        : "=h"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(packed);
}

__device__ __forceinline__ float fp4_finite_or_zero(float value) {
    return isfinite(value) ? value : 0.0f;
}
#endif

/* Fast FP32 SiLU for the fused gate_up epilogue. The shared silu_f32 helper
 * computes exp in double precision, which dominates Qwen4 gate_up epilogue
 * time on consumer Blackwell parts; __expf is accurate to ~2 ULP relative. */
__device__ __forceinline__ float fp4_silu_f32(float value) {
    return __fdividef(value, 1.0f + __expf(-value));
}

/* Quantization kernel: one 256-thread block per row, two passes over the row
 * (row amax for the global scale, then group scales and E2M1 codes). */
template <typename T>
__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_quantize_kernel(const T* __restrict__ input,
                         uint8_t* __restrict__ codes,
                         uint8_t* __restrict__ scales,
                         float* __restrict__ row_global_scales, uint64_t rows,
                         uint64_t cols) {
#if KESTREL_FP4_MMA_DEVICE
    const uint64_t row = static_cast<uint64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* src = input + row * cols;
    __shared__ float warp_max[kFp4Warps];

    const bool fast_path =
        cols <= 2048u && (cols % 16u) == 0u &&
        (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;
    if (fast_path) {
        /* Single global pass for rows up to 2048 elements: each thread owns
         * 8 contiguous elements, two threads form one 16-value scale group. */
        const uint32_t active_threads = static_cast<uint32_t>(cols >> 3);
        const uint32_t groups = static_cast<uint32_t>(cols >> 4);
        const bool active = tid < active_threads;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            const uint64_t elem = static_cast<uint64_t>(tid) * 8u;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(src + elem);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __nv_bfloat162 h2 =
                        *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
                    const float2 f2 = __bfloat1622float2(h2);
                    v[i * 2] = fp4_finite_or_zero(f2.x);
                    v[i * 2 + 1] = fp4_finite_or_zero(f2.y);
                }
            } else if constexpr (std::is_same_v<T, __half>) {
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(src + elem);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2 h2 =
                        *reinterpret_cast<const __half2*>(&w[i]);
                    const float2 f2 = __half22float2(h2);
                    v[i * 2] = fp4_finite_or_zero(f2.x);
                    v[i * 2 + 1] = fp4_finite_or_zero(f2.y);
                }
            } else {
                const float4 lo =
                    *reinterpret_cast<const float4*>(src + elem);
                const float4 hi =
                    *reinterpret_cast<const float4*>(src + elem + 4u);
                v[0] = fp4_finite_or_zero(lo.x);
                v[1] = fp4_finite_or_zero(lo.y);
                v[2] = fp4_finite_or_zero(lo.z);
                v[3] = fp4_finite_or_zero(lo.w);
                v[4] = fp4_finite_or_zero(hi.x);
                v[5] = fp4_finite_or_zero(hi.y);
                v[6] = fp4_finite_or_zero(hi.z);
                v[7] = fp4_finite_or_zero(hi.w);
            }
        }
        float local_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fabsf(v[i]));
        }
        const float pair_max =
            fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
        float warp_reduced = local_max;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            warp_reduced = fmaxf(
                warp_reduced,
                __shfl_xor_sync(0xFFFFFFFFu, warp_reduced, offset));
        }
        if (lane == 0u) {
            warp_max[warp] = warp_reduced;
        }
        __syncthreads();
        if (warp == 0u) {
            float total = lane < kFp4Warps ? warp_max[lane] : 0.0f;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                total = fmaxf(
                    total,
                    __shfl_xor_sync(0xFFFFFFFFu, total, offset));
            }
            if (lane == 0u) {
                warp_max[0] = total;
            }
        }
        __syncthreads();
        const float row_amax = warp_max[0];
        float global_scale = 1.0f;
        if (row_amax > 0.0f) {
            const float candidate =
                row_amax / (6.0f * kFp4ActivationTargetMaxScale);
            if (candidate > 0.0f && isfinite(candidate)) {
                global_scale = candidate;
            }
        }
        if (tid == 0u) {
            row_global_scales[row] = global_scale;
        }
        if (!active) {
            return;
        }
        const uint32_t group = tid >> 1;
        const uint32_t half = tid & 1u;
        uint8_t scale_byte = 0;
        if (pair_max > 0.0f) {
            const float raw_scale = pair_max / (6.0f * global_scale);
            scale_byte = fp4_f32_to_e4m3(raw_scale);
            if (scale_byte == 0u) {
                scale_byte = 1u;
            }
        }
        const float decoded_scale =
            native_decode_e4m3(scale_byte) * global_scale;
        const float inv_scale =
            decoded_scale > 0.0f ? (1.0f / decoded_scale) : 0.0f;
        const uint8_t b0 = fp4_pack_e2m1x2(v[0] * inv_scale, v[1] * inv_scale);
        const uint8_t b1 = fp4_pack_e2m1x2(v[2] * inv_scale, v[3] * inv_scale);
        const uint8_t b2 = fp4_pack_e2m1x2(v[4] * inv_scale, v[5] * inv_scale);
        const uint8_t b3 = fp4_pack_e2m1x2(v[6] * inv_scale, v[7] * inv_scale);
        const uint32_t word = static_cast<uint32_t>(b0) |
                              (static_cast<uint32_t>(b1) << 8) |
                              (static_cast<uint32_t>(b2) << 16) |
                              (static_cast<uint32_t>(b3) << 24);
        uint8_t* row_codes = codes + row * (cols >> 1);
        *reinterpret_cast<uint32_t*>(row_codes + group * 8u + half * 4u) =
            word;
        if (half == 0u) {
            scales[row * groups + group] = scale_byte;
        }
        return;
    }

    float local_max = 0.0f;
    for (uint64_t col = tid; col < cols; col += blockDim.x) {
        const float value = fp4_finite_or_zero(to_float(src[col]));
        local_max = fmaxf(local_max, fabsf(value));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max,
                                                     offset));
    }
    if (lane == 0u) {
        warp_max[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0u) {
        float total = lane < kFp4Warps ? warp_max[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            total = fmaxf(total, __shfl_xor_sync(0xFFFFFFFFu, total, offset));
        }
        if (lane == 0u) {
            warp_max[0] = total;
        }
    }
    __syncthreads();
    const float row_amax = warp_max[0];

    float global_scale = 1.0f;
    if (row_amax > 0.0f) {
        const float candidate =
            row_amax / (6.0f * kFp4ActivationTargetMaxScale);
        if (candidate > 0.0f && isfinite(candidate)) {
            global_scale = candidate;
        }
    }
    row_global_scales[row] = global_scale;

    const uint64_t groups = cols >> 4;
    const uint64_t row_code_bytes = cols >> 1;
    uint8_t* row_codes = codes + row * row_code_bytes;
    uint8_t* row_scales = scales + row * groups;
    for (uint64_t group = tid; group < groups; group += blockDim.x) {
        const T* group_src = src + (group << 4);
        float group_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float value = fp4_finite_or_zero(to_float(group_src[i]));
            group_max = fmaxf(group_max, fabsf(value));
        }
        uint8_t scale_byte = 0;
        if (group_max > 0.0f) {
            const float raw_scale = group_max / (6.0f * global_scale);
            scale_byte = fp4_f32_to_e4m3(raw_scale);
            if (scale_byte == 0u) {
                scale_byte = 1u; /* smallest UE4M3 subnormal */
            }
        }
        row_scales[group] = scale_byte;
        const float decoded_scale =
            native_decode_e4m3(scale_byte) * global_scale;
        const float inv_scale =
            decoded_scale > 0.0f ? (1.0f / decoded_scale) : 0.0f;
        uint8_t* group_codes = row_codes + (group << 3);
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            const float lo = fp4_finite_or_zero(to_float(group_src[pair * 2]));
            const float hi =
                fp4_finite_or_zero(to_float(group_src[pair * 2 + 1]));
            group_codes[pair] =
                fp4_pack_e2m1x2(lo * inv_scale, hi * inv_scale);
        }
    }
#else
    (void)input; (void)codes; (void)scales; (void)row_global_scales;
    (void)rows; (void)cols;
#endif
}

/* ---- Shared tile loaders ------------------------------------------------- */

/* Copies B (gate rows nbase.. and optional up rows n_out+nbase..) for K chunk
 * [k0, k0+128) into shared. Called by all 256 threads. */
template <bool FUSED, typename Stage>
__device__ __forceinline__ void fp4_load_b_stage(
    Stage* stage, const WeightDesc& weight, uint32_t nbase,
    uint64_t n_out, uint64_t k, uint64_t k0) {
    const unsigned tid = threadIdx.x;
    const uint64_t row_bytes = k >> 1;
    const uint64_t scale_row = k >> 4;
    const uint64_t byte_off = (k0 >> 1) + static_cast<uint64_t>(tid & 3u) * 16u;
    const uint32_t row_in_tile = tid >> 2;
    const uint64_t n = static_cast<uint64_t>(nbase) + row_in_tile;
    const bool valid =
        n < n_out && (byte_off + 16u <= row_bytes) && (k0 < k);
    const uint8_t* safe_codes = weight.qdata;
    const uint8_t* gate_src = weight.qdata + n * row_bytes + byte_off;
    fp4_cp_async_16(&stage->b_codes[0][row_in_tile][(tid & 3u) * 16u],
                    gate_src, valid, safe_codes);
    if constexpr (FUSED) {
        const uint64_t up_n = n_out + n;
        const uint8_t* up_src = weight.qdata + up_n * row_bytes + byte_off;
        fp4_cp_async_16(&stage->b_codes[1][row_in_tile][(tid & 3u) * 16u],
                        up_src, valid, safe_codes);
    }
    if (tid < static_cast<unsigned>(kFp4BlockN)) {
        const uint32_t scale_tile_row = tid;
        const uint64_t scale_n = static_cast<uint64_t>(nbase) + scale_tile_row;
        const uint64_t scale_off = k0 >> 4;
        const bool scale_valid =
            scale_n < n_out && (scale_off + kFp4ScaleStride <= scale_row) &&
            (k0 < k);
        const uint8_t* scale_base =
            reinterpret_cast<const uint8_t*>(weight.scales);
        fp4_cp_async_8(&stage->b_scales[0][scale_tile_row][0],
                       scale_base + scale_n * scale_row + scale_off,
                       scale_valid, scale_base);
        if constexpr (FUSED) {
            const uint64_t scale_up_n = n_out + scale_n;
            fp4_cp_async_8(&stage->b_scales[1][scale_tile_row][0],
                           scale_base + scale_up_n * scale_row + scale_off,
                           scale_valid, scale_base);
        }
    }
}

/* Contiguous A loader: rows [mbase, mbase+64) from a matrix quantized as
 * [rows, a_cols]. Logical K is k (a_cols >= k for padded mid rows). */
__device__ __forceinline__ void fp4_load_a_stage_contig(
    Fp4SharedStage* stage, const uint8_t* a_codes, const uint8_t* a_scales,
    uint64_t mbase, uint64_t m, uint64_t a_cols, uint64_t k, uint64_t k0) {
    const unsigned tid = threadIdx.x;
    const uint64_t code_row = a_cols >> 1;
    const uint64_t scale_row = a_cols >> 4;
    const uint32_t pos = tid >> 2;
    const uint32_t seg = tid & 3u;
    const uint64_t row = mbase + pos;
    const uint64_t byte_off = (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
    const bool valid =
        row < m && (byte_off + 16u <= code_row) && (k0 < k);
    fp4_cp_async_16(&stage->a_codes[pos][seg * 16u],
                    a_codes + row * code_row + byte_off, valid, a_codes);
    if (tid < static_cast<unsigned>(kFp4BlockM)) {
        const uint32_t sr = tid;
        const uint64_t srow = mbase + sr;
        const uint64_t soff = k0 >> 4;
        const bool svalid =
            srow < m && (soff + kFp4ScaleStride <= scale_row) && (k0 < k);
        fp4_cp_async_8(&stage->a_scales[sr][0],
                       a_scales + srow * scale_row + soff, svalid, a_scales);
    }
}

/* Grouped A loader. `key_is_row=false`: rows are tokens (key/slots) in the
 * hidden quantized buffer. `key_is_row=true`: rows are assignment keys in
 * the quantized mid buffer. */
template <bool KEY_IS_ROW>
__device__ __forceinline__ void fp4_load_a_stage_grouped(
    Fp4SharedStage* stage, const uint8_t* a_codes, const uint8_t* a_scales,
    const uint32_t* assignments, uint64_t begin, uint64_t m_start,
    uint64_t count, uint64_t slots, uint64_t a_cols, uint64_t k,
    uint64_t k0) {
    const unsigned tid = threadIdx.x;
    const uint64_t code_row = a_cols >> 1;
    const uint64_t scale_row = a_cols >> 4;
    const uint32_t pos = tid >> 2;
    const uint32_t seg = tid & 3u;
    const uint64_t local_pos = m_start + pos;
    const bool row_valid = local_pos < count;
    const uint32_t key =
        row_valid ? assignments[begin + local_pos] : 0u;
    const uint64_t arow =
        KEY_IS_ROW ? static_cast<uint64_t>(key)
                   : static_cast<uint64_t>(key) / slots;
    const uint64_t byte_off = (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
    const bool valid =
        row_valid && (byte_off + 16u <= code_row) && (k0 < k);
    fp4_cp_async_16(&stage->a_codes[pos][seg * 16u],
                    a_codes + arow * code_row + byte_off, valid, a_codes);
    if (tid < static_cast<unsigned>(kFp4BlockM)) {
        const uint32_t sr = tid;
        const uint64_t slocal = m_start + sr;
        const bool srow_valid = slocal < count;
        const uint32_t skey =
            srow_valid ? assignments[begin + slocal] : 0u;
        const uint64_t sarow =
            KEY_IS_ROW ? static_cast<uint64_t>(skey)
                       : static_cast<uint64_t>(skey) / slots;
        const uint64_t soff = k0 >> 4;
        const bool svalid =
            srow_valid && (soff + kFp4ScaleStride <= scale_row) && (k0 < k);
        fp4_cp_async_8(&stage->a_scales[sr][0],
                       a_scales + sarow * scale_row + soff, svalid, a_scales);
    }
}

/* ---- Warp tile compute -------------------------------------------------- */

constexpr int kFp4WarpNTiles = 4; /* 32 columns per warp */

/* One warp: 16x32 output tile, two K64 chunks per 128-K shared stage.
 * Warps are laid out 4 along M and 2 along N (64x64 block tile). */
template <bool FUSED>
__device__ __forceinline__ void fp4_compute_stage(
    const Fp4SharedStage* stage, unsigned warp_m, unsigned warp_n,
    unsigned lane, uint64_t k, uint64_t k0,
    float acc_gate[kFp4WarpNTiles][4],
    float acc_up[kFp4WarpNTiles][4]) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned arow0 = warp_m * 16u + g;
    const unsigned arow1 = arow0 + 8u;
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const uint64_t chunk_k = k0 + static_cast<uint64_t>(chunk) * 64u;
        if (chunk_k >= k) {
            break;
        }
        const uint32_t k_byte = static_cast<uint32_t>(chunk) * 32u + t * 4u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
            &stage->a_codes[arow0][k_byte]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
            &stage->a_codes[arow1][k_byte]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
            &stage->a_codes[arow0][k_byte + 16u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
            &stage->a_codes[arow1][k_byte + 16u]);
        /* Selector thread-id-a=0 reads lanes t=0 (row g) and t=1 (row g+8). */
        const unsigned sfa_row = (t == 1u) ? arow1 : arow0;
        const uint32_t sfa = *reinterpret_cast<const uint32_t*>(
            &stage->a_scales[sfa_row][static_cast<unsigned>(chunk) * 4u]);
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const unsigned brow = warp_n * 32u + static_cast<unsigned>(j) * 8u + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                &stage->b_codes[0][brow][k_byte]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                &stage->b_codes[0][brow][k_byte + 16u]);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(
                &stage->b_scales[0][brow][static_cast<unsigned>(chunk) * 4u]);
            fp4_mma_m16n8k64(acc_gate[j], a0, a1, a2, a3, b0, b1, sfa, sfb);
            if constexpr (FUSED) {
                const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(
                    &stage->b_codes[1][brow][k_byte]);
                const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(
                    &stage->b_codes[1][brow][k_byte + 16u]);
                const uint32_t sfu = *reinterpret_cast<const uint32_t*>(
                    &stage->b_scales[1][brow][static_cast<unsigned>(chunk) * 4u]);
                fp4_mma_m16n8k64(acc_up[j], a0, a1, a2, a3, bu0, bu1, sfa,
                                 sfu);
            }
        }
    }
}

/* Executes one 64x64 output tile over all K stages. `load_stage` is a
 * callable invoked as load_stage(stage_ptr, k0) by all threads. */
template <bool FUSED, typename Stage, typename Loader>
__device__ __forceinline__ void fp4_run_k_loop(
    Stage* stages, uint64_t k, unsigned warp_m, unsigned warp_n,
    unsigned lane, Loader&& load_stage,
    float acc_gate[kFp4WarpNTiles][4],
    float acc_up[kFp4WarpNTiles][4]) {
    const uint64_t num_stages = k / kFp4BlockK;
    if (num_stages == 0) {
        return;
    }
    load_stage(&stages[0], 0);
    fp4_cp_commit();
    fp4_cp_wait_all();
    __syncthreads();
    for (uint64_t s = 0; s < num_stages; ++s) {
        Stage* cur = &stages[s & 1ull];
        if (s + 1 < num_stages) {
            Stage* nxt = &stages[(s + 1) & 1ull];
            load_stage(nxt, (s + 1) * kFp4BlockK);
            fp4_cp_commit();
        }
        fp4_compute_stage<FUSED>(cur, warp_m, warp_n, lane, k,
                                 s * kFp4BlockK, acc_gate, acc_up);
        if (s + 1 < num_stages) {
            fp4_cp_wait_all();
            __syncthreads();
        }
    }
}

/* ---- Epilogue helpers --------------------------------------------------- */

/* Generic contiguous GEMM epilogue writes OutT*. */
template <typename OutT>
__device__ __forceinline__ void fp4_epilogue_gemm(
    const float acc[kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, OutT* out, uint64_t m, uint64_t n,
    uint64_t block_m, uint64_t block_n, unsigned warp_m, unsigned warp_n,
    unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint64_t row0 = block_m + warp_m * 16u + g;
    const uint64_t row1 = row0 + 8u;
    const uint64_t col0 = block_n + warp_n * 32u + t * 2u;
    const float w_scale = weight.global_scale;
    if (row0 < m) {
        const float scale = a_row_global[row0] * w_scale;
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const uint64_t c = col0 + static_cast<unsigned>(j) * 8u;
            if (c < n) {
                store_float(out + row0 * n + c, acc[j][0] * scale);
            }
            if (c + 1u < n) {
                store_float(out + row0 * n + c + 1u, acc[j][1] * scale);
            }
        }
    }
    if (row1 < m) {
        const float scale = a_row_global[row1] * w_scale;
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const uint64_t c = col0 + static_cast<unsigned>(j) * 8u;
            if (c < n) {
                store_float(out + row1 * n + c, acc[j][2] * scale);
            }
            if (c + 1u < n) {
                store_float(out + row1 * n + c + 1u, acc[j][3] * scale);
            }
        }
    }
}

/* Fused contiguous gate_up epilogue: writes float mid[m, intermediate]. */
__device__ __forceinline__ void fp4_epilogue_gate_up(
    const float acc_gate[kFp4WarpNTiles][4],
    const float acc_up[kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, float* mid, uint64_t m, uint64_t intermediate,
    uint64_t block_m, uint64_t block_n, unsigned warp_m, unsigned warp_n,
    unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint64_t row0 = block_m + warp_m * 16u + g;
    const uint64_t row1 = row0 + 8u;
    const uint64_t colbase = block_n + warp_n * 32u + t * 2u;
    const float w_scale = weight.global_scale;
    if (row0 < m) {
        const float scale = a_row_global[row0] * w_scale;
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const uint64_t c = colbase + static_cast<unsigned>(j) * 8u;
            if (c < intermediate) {
                const float gate = acc_gate[j][0] * scale;
                const float up = acc_up[j][0] * scale;
                mid[row0 * intermediate + c] = fp4_silu_f32(gate) * up;
            }
            if (c + 1u < intermediate) {
                const float gate = acc_gate[j][1] * scale;
                const float up = acc_up[j][1] * scale;
                mid[row0 * intermediate + c + 1u] = fp4_silu_f32(gate) * up;
            }
        }
    }
    if (row1 < m) {
        const float scale = a_row_global[row1] * w_scale;
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const uint64_t c = colbase + static_cast<unsigned>(j) * 8u;
            if (c < intermediate) {
                const float gate = acc_gate[j][2] * scale;
                const float up = acc_up[j][2] * scale;
                mid[row1 * intermediate + c] = fp4_silu_f32(gate) * up;
            }
            if (c + 1u < intermediate) {
                const float gate = acc_gate[j][3] * scale;
                const float up = acc_up[j][3] * scale;
                mid[row1 * intermediate + c + 1u] = fp4_silu_f32(gate) * up;
            }
        }
    }
}

/* ---- Contiguous kernels ------------------------------------------------- */

template <typename OutT>
__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_gemm_contig_kernel(const uint8_t* __restrict__ a_codes,
                            const uint8_t* __restrict__ a_scales,
                            const float* __restrict__ a_global,
                            WeightDesc weight, OutT* __restrict__ out,
                            uint64_t m, uint64_t n, uint64_t k) {
#if KESTREL_FP4_MMA_DEVICE
    __shared__ Fp4SharedStage stages[2];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1; /* 0..3 -> 64 M rows */
    const unsigned warp_n = warp & 1u; /* 0..1 -> 64 N cols */
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.x) * kFp4BlockN;
    const uint64_t block_m = static_cast<uint64_t>(blockIdx.y) * kFp4BlockM;
    float acc[kFp4WarpNTiles][4] = {};
    float unused_up[kFp4WarpNTiles][4] = {};
    auto loader = [&](Fp4SharedStage* st, uint64_t k0) {
        fp4_load_a_stage_contig(st, a_codes, a_scales, block_m, m, k, k, k0);
        fp4_load_b_stage<false>(st, weight, static_cast<uint32_t>(block_n), n,
                                k, k0);
    };
    fp4_run_k_loop<false>(stages, k, warp_m, warp_n, lane, loader, acc,
                          unused_up);
    fp4_epilogue_gemm<OutT>(acc, a_global, weight, out, m, n, block_m, block_n,
                            warp_m, warp_n, lane);
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)weight; (void)out;
    (void)m; (void)n; (void)k;
#endif
}

__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_gate_up_contig_kernel(const uint8_t* __restrict__ a_codes,
                               const uint8_t* __restrict__ a_scales,
                               const float* __restrict__ a_global,
                               WeightDesc weight, float* __restrict__ mid,
                               uint64_t m, uint64_t intermediate, uint64_t k) {
#if KESTREL_FP4_MMA_DEVICE
    __shared__ Fp4SharedStage stages[2];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.x) * kFp4BlockN;
    const uint64_t block_m = static_cast<uint64_t>(blockIdx.y) * kFp4BlockM;
    float acc_gate[kFp4WarpNTiles][4] = {};
    float acc_up[kFp4WarpNTiles][4] = {};
    auto loader = [&](Fp4SharedStage* st, uint64_t k0) {
        fp4_load_a_stage_contig(st, a_codes, a_scales, block_m, m, k, k, k0);
        fp4_load_b_stage<true>(st, weight, static_cast<uint32_t>(block_n),
                               intermediate, k, k0);
    };
    fp4_run_k_loop<true>(stages, k, warp_m, warp_n, lane, loader, acc_gate,
                         acc_up);
    fp4_epilogue_gate_up(acc_gate, acc_up, a_global, weight, mid, m,
                         intermediate, block_m, block_n, warp_m, warp_n, lane);
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)weight; (void)mid;
    (void)m; (void)intermediate; (void)k;
#endif
}

/* ---- Grouped kernels ---------------------------------------------------- */

__device__ __forceinline__ WeightDesc fp4_pool_weight_desc(
    const ExpertPoolKernelDesc& pool, uint32_t slot, bool gate_up) {
    WeightDesc desc{};
    desc.values = nullptr;
    desc.kind = pool.quant_kind;
    desc.group_size = pool.group_size;
    desc.global_scale = 1.0f;
    const uint64_t slot_offset = static_cast<uint64_t>(slot);
    if (gate_up) {
        desc.qdata =
            pool.gate_up_data + slot_offset * pool.gate_up_data_bytes;
        desc.scales = reinterpret_cast<const uint16_t*>(
            pool.gate_up_scales + slot_offset * pool.gate_up_scale_bytes);
        desc.global_scale = pool.gate_up_global_scales[slot_offset];
    } else {
        desc.qdata = pool.down_data + slot_offset * pool.down_data_bytes;
        desc.scales = reinterpret_cast<const uint16_t*>(
            pool.down_scales + slot_offset * pool.down_scale_bytes);
        desc.global_scale = pool.down_global_scales[slot_offset];
    }
    return desc;
}

__device__ __forceinline__ void fp4_epilogue_grouped_gate_up(
    const float acc_gate[kFp4WarpNTiles][4],
    const float acc_up[kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* assignments, uint64_t begin,
    uint64_t count, uint64_t m_start, uint64_t slots, uint64_t rows,
    uint64_t max_intermediate, float* mid, uint64_t block_n,
    unsigned warp_m, unsigned warp_n, unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint64_t pos0 = m_start + warp_m * 16u + g;
    const uint64_t pos1 = pos0 + 8u;
    const uint64_t colbase = block_n + warp_n * 32u + t * 2u;
    const float w_scale = weight.global_scale;
    for (int half = 0; half < 2; ++half) {
        const uint64_t pos = half == 0 ? pos0 : pos1;
        if (pos >= count) {
            continue;
        }
        const uint32_t key = assignments[begin + pos];
        const uint64_t token = static_cast<uint64_t>(key) / slots;
        const float scale = a_row_global[token] * w_scale;
        const int dbase = half == 0 ? 0 : 2;
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const uint64_t c = colbase + static_cast<unsigned>(j) * 8u;
            if (c < rows) {
                const float gate = acc_gate[j][dbase] * scale;
                const float up = acc_up[j][dbase] * scale;
                mid[static_cast<uint64_t>(key) * max_intermediate + c] =
                    fp4_silu_f32(gate) * up;
            }
            if (c + 1u < rows) {
                const float gate = acc_gate[j][dbase + 1] * scale;
                const float up = acc_up[j][dbase + 1] * scale;
                mid[static_cast<uint64_t>(key) * max_intermediate + c + 1u] =
                    fp4_silu_f32(gate) * up;
            }
        }
    }
}

/* Quantizes one 16-column group of a mid row during the fused gate_up
 * epilogue. All four t lanes of a row participate in the shuffles even when
 * `valid` is false so partial tiles stay warp-converged. Writes two packed
 * E2M1 code bytes per lane and the positive group maximum (lane t == 0). */
__device__ __forceinline__ void fp4_quant_write_group(
    float v0, float v1, float v2, float v3, bool valid, uint32_t key,
    unsigned lane_t, unsigned group_col, uint64_t max_intermediate,
    uint8_t* mid_codes, float* mid_group_max) {
#if KESTREL_FP4_MMA_DEVICE
    if (!valid) {
        v0 = 0.0f;
        v1 = 0.0f;
        v2 = 0.0f;
        v3 = 0.0f;
    } else {
        v0 = fp4_finite_or_zero(v0);
        v1 = fp4_finite_or_zero(v1);
        v2 = fp4_finite_or_zero(v2);
        v3 = fp4_finite_or_zero(v3);
    }
    float local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                            fmaxf(fabsf(v2), fabsf(v3)));
    float group_max = local_max;
    group_max = fmaxf(group_max, __shfl_xor_sync(0xFFFFFFFFu, group_max, 1));
    group_max = fmaxf(group_max, __shfl_xor_sync(0xFFFFFFFFu, group_max, 2));
    if (valid) {
        const uint64_t row_code_bytes = max_intermediate >> 1;
        uint8_t* code = mid_codes + static_cast<uint64_t>(key) * row_code_bytes +
                        (static_cast<uint64_t>(group_col) << 3);
        const float inv = group_max > 0.0f ? __fdividef(6.0f, group_max) : 0.0f;
        code[lane_t] = fp4_pack_e2m1x2(v0 * inv, v1 * inv);
        code[4u + lane_t] = fp4_pack_e2m1x2(v2 * inv, v3 * inv);
        if (lane_t == 0u) {
            mid_group_max[static_cast<uint64_t>(key) *
                              (max_intermediate >> 4) +
                          group_col] = group_max;
        }
    }
#else
    (void)v0; (void)v1; (void)v2; (void)v3; (void)valid; (void)key;
    (void)lane_t; (void)group_col; (void)max_intermediate; (void)mid_codes;
    (void)mid_group_max;
#endif
}

__device__ __forceinline__ void fp4_epilogue_grouped_gate_up_quant(
    const float acc_gate[kFp4WarpNTiles][4],
    const float acc_up[kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* assignments, uint64_t begin,
    uint64_t count, uint64_t m_start, uint64_t slots, uint64_t rows,
    uint64_t max_intermediate, uint8_t* mid_codes, float* mid_group_max,
    uint64_t block_n, unsigned warp_m, unsigned warp_n, unsigned lane) {
    (void)rows;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned group_base =
        static_cast<unsigned>((block_n >> 4) + warp_n * 2u);
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint64_t pos = m_start + warp_m * 16u + g +
                             static_cast<unsigned>(half) * 8u;
        const bool valid = pos < count;
        uint32_t key = 0u;
        float scale = 0.0f;
        if (valid) {
            key = assignments[begin + pos];
            const uint64_t token = static_cast<uint64_t>(key) / slots;
            scale = a_row_global[token] * w_scale;
        }
        const int dbase = half == 0 ? 0 : 2;
        float values[8];
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            float gate0 = 0.0f;
            float up0 = 0.0f;
            float gate1 = 0.0f;
            float up1 = 0.0f;
            if (valid) {
                gate0 = acc_gate[j][dbase] * scale;
                up0 = acc_up[j][dbase] * scale;
                gate1 = acc_gate[j][dbase + 1] * scale;
                up1 = acc_up[j][dbase + 1] * scale;
            }
            values[j * 2] = valid ? fp4_silu_f32(gate0) * up0 : 0.0f;
            values[j * 2 + 1] = valid ? fp4_silu_f32(gate1) * up1 : 0.0f;
        }
        fp4_quant_write_group(values[0], values[1], values[2], values[3],
                              valid, key, t, group_base, max_intermediate,
                              mid_codes, mid_group_max);
        fp4_quant_write_group(values[4], values[5], values[6], values[7],
                              valid, key, t, group_base + 1u,
                              max_intermediate, mid_codes, mid_group_max);
    }
    (void)block_n;
}

__device__ __forceinline__ void fp4_epilogue_grouped_gate_up_quant_128(
    const float acc_gate[2][kFp4WarpNTiles][4],
    const float acc_up[2][kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* assignments, uint64_t begin,
    uint64_t count, uint64_t m_start, uint64_t slots, uint64_t rows,
    uint64_t max_intermediate, uint8_t* mid_codes, float* mid_group_max,
    uint64_t block_n, unsigned warp_m, unsigned warp_n, unsigned lane) {
    (void)rows;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned group_base =
        static_cast<unsigned>((block_n >> 4) + warp_n * 2u);
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint64_t pos = m_start + warp_m * 32u +
                                 static_cast<unsigned>(msub) * 16u + g +
                                 static_cast<unsigned>(half) * 8u;
            const bool valid = pos < count;
            uint32_t key = 0u;
            float scale = 0.0f;
            if (valid) {
                key = assignments[begin + pos];
                const uint64_t token = static_cast<uint64_t>(key) / slots;
                scale = a_row_global[token] * w_scale;
            }
            const int dbase = half == 0 ? 0 : 2;
            float values[8];
#pragma unroll
            for (int j = 0; j < kFp4WarpNTiles; ++j) {
                float gate0 = 0.0f;
                float up0 = 0.0f;
                float gate1 = 0.0f;
                float up1 = 0.0f;
                if (valid) {
                    gate0 = acc_gate[msub][j][dbase] * scale;
                    up0 = acc_up[msub][j][dbase] * scale;
                    gate1 = acc_gate[msub][j][dbase + 1] * scale;
                    up1 = acc_up[msub][j][dbase + 1] * scale;
                }
                values[j * 2] = valid ? fp4_silu_f32(gate0) * up0 : 0.0f;
                values[j * 2 + 1] = valid ? fp4_silu_f32(gate1) * up1 : 0.0f;
            }
            fp4_quant_write_group(values[0], values[1], values[2], values[3],
                                  valid, key, t, group_base, max_intermediate,
                                  mid_codes, mid_group_max);
            fp4_quant_write_group(values[4], values[5], values[6], values[7],
                                  valid, key, t, group_base + 1u,
                                  max_intermediate, mid_codes, mid_group_max);
        }
    }
    (void)block_n;
}

__device__ __forceinline__ void fp4_epilogue_grouped_gate_up_quant_128_pre(
    const float acc_gate[2][kFp4WarpNTiles][4],
    const float acc_up[2][kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* __restrict__ tile_keys,
    const uint32_t* __restrict__ tile_arows, uint64_t count, uint64_t m_start,
    uint64_t rows, uint64_t max_intermediate, uint8_t* mid_codes,
    float* mid_group_max, uint64_t block_n, unsigned warp_m,
    unsigned warp_n, unsigned lane) {
    (void)rows;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned group_base =
        static_cast<unsigned>((block_n >> 4) + warp_n * 2u);
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned local = warp_m * 32u +
                                   static_cast<unsigned>(msub) * 16u + g +
                                   static_cast<unsigned>(half) * 8u;
            const uint64_t pos = m_start + local;
            const bool valid = pos < count;
            const uint32_t key = valid ? tile_keys[local] : 0u;
            const float scale =
                valid ? a_row_global[tile_arows[local]] * w_scale : 0.0f;
            const int dbase = half == 0 ? 0 : 2;
            float values[8];
#pragma unroll
            for (int j = 0; j < kFp4WarpNTiles; ++j) {
                float gate0 = 0.0f, up0 = 0.0f, gate1 = 0.0f, up1 = 0.0f;
                if (valid) {
                    gate0 = acc_gate[msub][j][dbase] * scale;
                    up0 = acc_up[msub][j][dbase] * scale;
                    gate1 = acc_gate[msub][j][dbase + 1] * scale;
                    up1 = acc_up[msub][j][dbase + 1] * scale;
                }
                values[j * 2] = valid ? fp4_silu_f32(gate0) * up0 : 0.0f;
                values[j * 2 + 1] = valid ? fp4_silu_f32(gate1) * up1 : 0.0f;
            }
            fp4_quant_write_group(values[0], values[1], values[2], values[3],
                                  valid, key, t, group_base, max_intermediate,
                                  mid_codes, mid_group_max);
            fp4_quant_write_group(values[4], values[5], values[6], values[7],
                                  valid, key, t, group_base + 1u,
                                  max_intermediate, mid_codes, mid_group_max);
        }
    }
}

__device__ __forceinline__ void fp4_stage_quant_group(
    float v0, float v1, float v2, float v3, bool valid, unsigned lane_t,
    unsigned row_local, unsigned group_local, uint8_t* stage_codes,
    float* stage_gmax) {
#if KESTREL_FP4_MMA_DEVICE
    if (!valid) {
        v0 = 0.0f;
        v1 = 0.0f;
        v2 = 0.0f;
        v3 = 0.0f;
    } else {
        v0 = fp4_finite_or_zero(v0);
        v1 = fp4_finite_or_zero(v1);
        v2 = fp4_finite_or_zero(v2);
        v3 = fp4_finite_or_zero(v3);
    }
    float local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                            fmaxf(fabsf(v2), fabsf(v3)));
    float group_max = local_max;
    group_max = fmaxf(group_max, __shfl_xor_sync(0xFFFFFFFFu, group_max, 1));
    group_max = fmaxf(group_max, __shfl_xor_sync(0xFFFFFFFFu, group_max, 2));
    const float inv = group_max > 0.0f ? __fdividef(6.0f, group_max) : 0.0f;
    uint8_t* code = stage_codes + row_local * 32u + group_local * 8u;
    code[lane_t] = fp4_pack_e2m1x2(v0 * inv, v1 * inv);
    code[4u + lane_t] = fp4_pack_e2m1x2(v2 * inv, v3 * inv);
    if (lane_t == 0u) {
        stage_gmax[row_local * 4u + group_local] = group_max;
    }
#else
    (void)v0; (void)v1; (void)v2; (void)v3; (void)valid; (void)lane_t;
    (void)row_local; (void)group_local; (void)stage_codes; (void)stage_gmax;
#endif
}

__device__ __forceinline__ void fp4_epilogue_grouped_gate_up_quant_128_stage(
    const float acc_gate[2][kFp4WarpNTiles][4],
    const float acc_up[2][kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* __restrict__ tile_keys,
    const uint32_t* __restrict__ tile_arows, uint64_t count, uint64_t m_start,
    uint64_t max_intermediate, uint8_t* __restrict__ mid_codes,
    float* __restrict__ mid_group_max, uint64_t block_n, unsigned warp_m,
    unsigned warp_n, unsigned lane, uint8_t* stage_codes,
    float* stage_gmax) {
    (void)a_row_global;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned local = warp_m * 32u +
                                   static_cast<unsigned>(msub) * 16u + g +
                                   static_cast<unsigned>(half) * 8u;
            const uint64_t pos = m_start + local;
            const bool valid = pos < count;
            const float scale =
                valid ? a_row_global[tile_arows[local]] * w_scale : 0.0f;
            const int dbase = half == 0 ? 0 : 2;
            float values[8];
#pragma unroll
            for (int j = 0; j < kFp4WarpNTiles; ++j) {
                float gate0 = 0.0f, up0 = 0.0f, gate1 = 0.0f, up1 = 0.0f;
                if (valid) {
                    gate0 = acc_gate[msub][j][dbase] * scale;
                    up0 = acc_up[msub][j][dbase] * scale;
                    gate1 = acc_gate[msub][j][dbase + 1] * scale;
                    up1 = acc_up[msub][j][dbase + 1] * scale;
                }
                values[j * 2] = valid ? fp4_silu_f32(gate0) * up0 : 0.0f;
                values[j * 2 + 1] = valid ? fp4_silu_f32(gate1) * up1 : 0.0f;
            }
            const unsigned group_local = warp_n * 2u;
            fp4_stage_quant_group(values[0], values[1], values[2], values[3],
                                  valid, t, local, group_local, stage_codes,
                                  stage_gmax);
            fp4_stage_quant_group(values[4], values[5], values[6], values[7],
                                  valid, t, local, group_local + 1u,
                                  stage_codes, stage_gmax);
        }
    }
    const unsigned tid = threadIdx.x;
    __syncthreads();
    if (tid < 256u) {
        const unsigned row = tid >> 1;
        if (m_start + row < count) {
            const uint4 v = *reinterpret_cast<const uint4*>(
                stage_codes + row * 32u + (tid & 1u) * 16u);
            const uint32_t key = tile_keys[row];
            const uint64_t dst =
                static_cast<uint64_t>(key) * (max_intermediate >> 1) +
                (block_n >> 1) + (tid & 1u) * 16u;
            *reinterpret_cast<uint4*>(mid_codes + dst) = v;
        }
    }
    if (tid < 128u) {
        if (m_start + tid < count) {
            const uint4 v =
                *reinterpret_cast<const uint4*>(stage_gmax + tid * 4u);
            const uint32_t key = tile_keys[tid];
            const uint64_t dst =
                static_cast<uint64_t>(key) * (max_intermediate >> 4) +
                (block_n >> 4);
            *reinterpret_cast<uint4*>(mid_group_max + dst) = v;
        }
    }
}

__device__ __forceinline__ void fp4_epilogue_grouped_gate_up_quant_128_vec(
    const float acc_gate[2][kFp4WarpNTiles][4],
    const float acc_up[2][kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* __restrict__ tile_keys,
    const uint32_t* __restrict__ tile_arows, uint64_t count, uint64_t m_start,
    uint64_t max_intermediate, uint8_t* __restrict__ mid_codes,
    float* __restrict__ mid_group_max, uint64_t block_n, unsigned warp_m,
    unsigned warp_n, unsigned lane) {
#if KESTREL_FP4_MMA_DEVICE
    (void)a_row_global;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned quad_base = lane & ~3u;
    const float w_scale = weight.global_scale;
    const uint64_t row_code_bytes = max_intermediate >> 1;
    const uint32_t group_base =
        static_cast<uint32_t>((block_n >> 4) + warp_n * 2u);
    const uint64_t byte_col = (block_n >> 1) + warp_n * 16u + t * 4u;
#pragma unroll
    for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned local = warp_m * 32u +
                                   static_cast<unsigned>(msub) * 16u + g +
                                   static_cast<unsigned>(half) * 8u;
            const uint64_t pos = m_start + local;
            const bool valid = pos < count;
            const uint32_t key = valid ? tile_keys[local] : 0u;
            const float scale =
                valid ? a_row_global[tile_arows[local]] * w_scale : 0.0f;
            const int dbase = half == 0 ? 0 : 2;
            float v[8];
#pragma unroll
            for (int j = 0; j < kFp4WarpNTiles; ++j) {
                float gate0 = 0.0f, up0 = 0.0f, gate1 = 0.0f, up1 = 0.0f;
                if (valid) {
                    gate0 = acc_gate[msub][j][dbase] * scale;
                    up0 = acc_up[msub][j][dbase] * scale;
                    gate1 = acc_gate[msub][j][dbase + 1] * scale;
                    up1 = acc_up[msub][j][dbase + 1] * scale;
                }
                v[j * 2] = valid ? fp4_silu_f32(gate0) * up0 : 0.0f;
                v[j * 2 + 1] = valid ? fp4_silu_f32(gate1) * up1 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = fp4_finite_or_zero(v[i]);
            }
            float mx0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                              fmaxf(fabsf(v[2]), fabsf(v[3])));
            float mx1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])),
                              fmaxf(fabsf(v[6]), fabsf(v[7])));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
            const float inv0 = mx0 > 0.0f ? __fdividef(6.0f, mx0) : 0.0f;
            const float inv1 = mx1 > 0.0f ? __fdividef(6.0f, mx1) : 0.0f;
            const uint32_t p0 = fp4_pack_e2m1x2(v[0] * inv0, v[1] * inv0);
            const uint32_t p1 = fp4_pack_e2m1x2(v[2] * inv0, v[3] * inv0);
            const uint32_t q0 = fp4_pack_e2m1x2(v[4] * inv1, v[5] * inv1);
            const uint32_t q1 = fp4_pack_e2m1x2(v[6] * inv1, v[7] * inv1);
            const uint32_t all = p0 | (p1 << 8) | (q0 << 16) | (q1 << 24);
            const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, all, quad_base + 0u);
            const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, all, quad_base + 1u);
            const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, all, quad_base + 2u);
            const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, all, quad_base + 3u);
            const uint32_t shift = t * 8u;
            const uint32_t word =
                ((a0 >> shift) & 0xFFu) |
                (((a1 >> shift) & 0xFFu) << 8) |
                (((a2 >> shift) & 0xFFu) << 16) |
                (((a3 >> shift) & 0xFFu) << 24);
            if (valid) {
                *reinterpret_cast<uint32_t*>(
                    mid_codes + static_cast<uint64_t>(key) * row_code_bytes +
                    byte_col) = word;
                if (t == 0u) {
                    *reinterpret_cast<uint2*>(
                        mid_group_max +
                        static_cast<uint64_t>(key) *
                            (max_intermediate >> 4) +
                        group_base) = make_uint2(__float_as_uint(mx0),
                                                 __float_as_uint(mx1));
                }
            }
        }
    }

#endif
}

__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_moe_gate_up_grouped_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_gate_up,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, float* __restrict__ mid,
    uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    __shared__ Fp4SharedStage stages[2];
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * kFp4BlockN;
    WeightDesc weight{};
    uint64_t rows = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, true);
        rows = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_gate_up;
        rows = shared_intermediate;
    }
    if (block_n >= rows) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t k = hidden_size;
    const uint64_t m_stride =
        static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kFp4BlockM);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM;
         m_start < count; m_start += m_stride) {
        float acc_gate[kFp4WarpNTiles][4] = {};
        float acc_up[kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStage* st, uint64_t k0) {
            fp4_load_a_stage_grouped<false>(
                st, a_codes, a_scales, assignments, begin, m_start, count,
                slots, hidden_size, hidden_size, k0);
            fp4_load_b_stage<true>(st, weight, static_cast<uint32_t>(block_n),
                                   rows, hidden_size, k0);
        };
        fp4_run_k_loop<true>(stages, k, warp_m, warp_n, lane, loader,
                             acc_gate, acc_up);
        fp4_epilogue_grouped_gate_up(
            acc_gate, acc_up, a_global, weight, assignments, begin, count,
            m_start, slots, rows, max_intermediate, mid, block_n, warp_m,
            warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets;
    (void)shared_gate_up; (void)has_shared; (void)num_experts; (void)top_k;
    (void)slots; (void)intermediate; (void)shared_intermediate;
    (void)hidden_size; (void)max_intermediate; (void)mid; (void)group_base;
#endif
}

__device__ __forceinline__ void fp4_store_partial(float* ptr, float value) {
    *ptr = value;
}
__device__ __forceinline__ void fp4_store_partial(__half* ptr, float value) {
    *ptr = __float2half_rn(value);
}

template <typename OutT>
__device__ __forceinline__ void fp4_epilogue_grouped_down(
    const float acc[kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* assignments, uint64_t begin,
    uint64_t count, uint64_t m_start, uint64_t hidden_size,
    OutT* partial, uint64_t block_n, unsigned warp_m, unsigned warp_n,
    unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint64_t pos0 = m_start + warp_m * 16u + g;
    const uint64_t pos1 = pos0 + 8u;
    const uint64_t colbase = block_n + warp_n * 32u + t * 2u;
    const float w_scale = weight.global_scale;
    for (int half = 0; half < 2; ++half) {
        const uint64_t pos = half == 0 ? pos0 : pos1;
        if (pos >= count) {
            continue;
        }
        const uint32_t key = assignments[begin + pos];
        const float scale = a_row_global[key] * w_scale;
        const int dbase = half == 0 ? 0 : 2;
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const uint64_t d = colbase + static_cast<unsigned>(j) * 8u;
            if (d < hidden_size) {
                fp4_store_partial(
                    partial + static_cast<uint64_t>(key) * hidden_size + d,
                    acc[j][dbase] * scale);
            }
            if (d + 1u < hidden_size) {
                fp4_store_partial(
                    partial + static_cast<uint64_t>(key) * hidden_size + d +
                        1u,
                    acc[j][dbase + 1] * scale);
            }
        }
    }
}

template <typename OutT>
__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_moe_down_grouped_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_down,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, OutT* __restrict__ partial,
    uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    __shared__ Fp4SharedStage stages[2];
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * kFp4BlockN;
    WeightDesc weight{};
    uint64_t k = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, false);
        k = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_down;
        k = shared_intermediate;
    }
    if (block_n >= hidden_size) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t m_stride =
        static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kFp4BlockM);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM;
         m_start < count; m_start += m_stride) {
        float acc[kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStage* st, uint64_t k0) {
            fp4_load_a_stage_grouped<true>(
                st, a_codes, a_scales, assignments, begin, m_start, count,
                slots, max_intermediate, k, k0);
            fp4_load_b_stage<false>(st, weight, static_cast<uint32_t>(block_n),
                                    hidden_size, k, k0);
        };
        /* Non-fused compute never touches acc_up. */
        fp4_run_k_loop<false>(stages, k, warp_m, warp_n, lane, loader, acc,
                              acc);
        fp4_epilogue_grouped_down(acc, a_global, weight, assignments, begin,
                                  count, m_start, hidden_size, partial,
                                  block_n, warp_m, warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_down;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)partial; (void)group_base;
#endif
}


/* ---- 128-row grouped kernels -------------------------------------------- */

template <typename Stage>
__device__ __forceinline__ void fp4_load_a_stage_grouped_128_impl(
    Stage* stage, const uint8_t* a_codes, const uint8_t* a_scales,
    const uint32_t* assignments, uint64_t begin, uint64_t m_start,
    uint64_t count, uint64_t slots, uint64_t a_cols, uint64_t k, uint64_t k0,
    bool key_is_row, int active_m_warps) {
    const unsigned tid = threadIdx.x;
    const uint64_t code_row = a_cols >> 1;
    const uint64_t scale_row = a_cols >> 4;
    const uint32_t seg = tid & 3u;
    const uint64_t byte_off = (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
    const int active_rows = active_m_warps * 32;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (pass * 64 >= active_rows) {
            continue;
        }
        const uint32_t pos =
            (tid >> 2) + static_cast<unsigned>(pass) * kFp4BlockM;
        const uint64_t local_pos = m_start + pos;
        const bool row_valid = local_pos < count;
        const uint32_t key =
            row_valid ? assignments[begin + local_pos] : 0u;
        const uint64_t arow =
            key_is_row ? static_cast<uint64_t>(key)
                       : static_cast<uint64_t>(key) / slots;
        const bool valid =
            row_valid && (byte_off + 16u <= code_row) && (k0 < k);
        fp4_cp_async_16(&stage->a_codes[pos][seg * 16u],
                        a_codes + arow * code_row + byte_off, valid, a_codes);
    }
    if (tid < static_cast<unsigned>(active_rows)) {
        const uint32_t sr = tid;
        const uint64_t slocal = m_start + sr;
        const bool srow_valid = slocal < count;
        const uint32_t skey =
            srow_valid ? assignments[begin + slocal] : 0u;
        const uint64_t sarow =
            key_is_row ? static_cast<uint64_t>(skey)
                       : static_cast<uint64_t>(skey) / slots;
        const uint64_t soff = k0 >> 4;
        const bool svalid =
            srow_valid && (soff + kFp4ScaleStride <= scale_row) && (k0 < k);
        fp4_cp_async_8(&stage->a_scales[sr][0],
                       a_scales + sarow * scale_row + soff, svalid, a_scales);
    }
}

/* 128-row grouped A loader with per-tile preloaded token row indices (no
 * per-stage assignment lookup or integer division). */
template <typename Stage>
__device__ __forceinline__ void fp4_load_a_stage_grouped_128_pre(
    Stage* stage, const uint8_t* a_codes, const uint8_t* a_scales,
    const uint32_t* __restrict__ tile_arows, uint64_t m_start, uint64_t count,
    uint64_t a_cols, uint64_t k, uint64_t k0, int active_m_warps) {
    const unsigned tid = threadIdx.x;
    const uint64_t code_row = a_cols >> 1;
    const uint64_t scale_row = a_cols >> 4;
    const uint32_t seg = tid & 3u;
    const uint64_t byte_off = (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
    const int active_rows = active_m_warps * 32;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (pass * 64 >= active_rows) {
            continue;
        }
        const uint32_t pos =
            (tid >> 2) + static_cast<unsigned>(pass) * kFp4BlockM;
        if (static_cast<int>(pos) >= active_rows) {
            continue;
        }
        const uint64_t local_pos = m_start + pos;
        const bool row_valid = local_pos < count;
        const uint64_t arow = tile_arows[pos];
        const bool valid =
            row_valid && (byte_off + 16u <= code_row) && (k0 < k);
        fp4_cp_async_16(&stage->a_codes[pos][seg * 16u],
                        a_codes + arow * code_row + byte_off, valid, a_codes);
    }
    if (tid < static_cast<unsigned>(active_rows)) {
        const uint64_t slocal = m_start + tid;
        const bool srow_valid = slocal < count;
        const uint64_t sarow = tile_arows[tid];
        const uint64_t soff = k0 >> 4;
        const bool svalid =
            srow_valid && (soff + kFp4ScaleStride <= scale_row) && (k0 < k);
        fp4_cp_async_8(&stage->a_scales[tid][0],
                       a_scales + sarow * scale_row + soff, svalid, a_scales);
    }
}

template <bool FUSED, typename Stage>
__device__ __forceinline__ void fp4_compute_stage_128(
    const Stage* stage, unsigned warp_m, unsigned warp_n,
    unsigned lane, uint64_t k, uint64_t k0, int active_m_warps,
    float acc_gate[2][kFp4WarpNTiles][4],
    float acc_up[2][kFp4WarpNTiles][4]) {
    if (warp_m >= static_cast<unsigned>(active_m_warps)) {
        return;
    }
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned row_base = warp_m * 32u;
    const unsigned col_base = warp_n * 32u;
    const unsigned matrix = lane >> 3;
    const unsigned row_in8 = lane & 7u;
    const unsigned prov_matrix = (lane < 16u) ? (lane >> 3) : 0u;
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const uint64_t chunk_k = k0 + static_cast<uint64_t>(chunk) * 64u;
        if (chunk_k >= k) {
            break;
        }
        uint32_t af[2][4];
        uint32_t sfa[2];
#pragma unroll
        for (int msub = 0; msub < 2; ++msub) {
            const unsigned arow_addr = row_base +
                static_cast<unsigned>(msub) * 16u +
                ((matrix & 1u) ? 8u : 0u) + row_in8;
            const unsigned lseg = static_cast<unsigned>(chunk) * 2u +
                                  ((matrix >> 1) & 1u);
            const uint32_t aaddr =
                fp4_shared_addr(&stage->a_codes[arow_addr][lseg * 16u]);
            fp4_ldmatrix_x4(af[msub], aaddr);
            const unsigned arow0 =
                row_base + static_cast<unsigned>(msub) * 16u + g;
            const unsigned arow1 = arow0 + 8u;
            const unsigned sfa_row = (t == 1u) ? arow1 : arow0;
            sfa[msub] = *reinterpret_cast<const uint32_t*>(
                &stage->a_scales[sfa_row][static_cast<unsigned>(chunk) * 4u]);
        }
#pragma unroll
        for (int j = 0; j < kFp4WarpNTiles; ++j) {
            const unsigned brow_base =
                col_base + static_cast<unsigned>(j) * 8u;
            const unsigned prow = brow_base + row_in8;
            const unsigned pseg =
                static_cast<unsigned>(chunk) * 2u + prov_matrix;
            const uint32_t baddr =
                fp4_shared_addr(&stage->b_codes[0][prow][pseg * 16u]);
            uint32_t b0 = 0u, b1 = 0u;
            fp4_ldmatrix_x2(b0, b1, baddr);
            const unsigned brow = brow_base + g;
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(
                &stage->b_scales[0][brow][static_cast<unsigned>(chunk) * 4u]);
            uint32_t bu0 = 0u, bu1 = 0u, sfu = 0u;
            if constexpr (FUSED) {
                const uint32_t buaddr =
                    fp4_shared_addr(&stage->b_codes[1][prow][pseg * 16u]);
                fp4_ldmatrix_x2(bu0, bu1, buaddr);
                sfu = *reinterpret_cast<const uint32_t*>(
                    &stage->b_scales[1][brow]
                                    [static_cast<unsigned>(chunk) * 4u]);
            }
#pragma unroll
            for (int msub = 0; msub < 2; ++msub) {
                fp4_mma_m16n8k64(acc_gate[msub][j], af[msub][0], af[msub][1],
                                 af[msub][2], af[msub][3], b0, b1,
                                 sfa[msub], sfb);
                if constexpr (FUSED) {
                    fp4_mma_m16n8k64(acc_up[msub][j], af[msub][0],
                                     af[msub][1], af[msub][2], af[msub][3],
                                     bu0, bu1, sfa[msub], sfu);
                }
            }
        }
    }
}

template <bool FUSED, typename Stage, typename Loader>
__device__ __forceinline__ void fp4_run_k_loop_128(
    Stage* stages, uint64_t k, unsigned warp_m, unsigned warp_n,
    unsigned lane, int active_m_warps, Loader&& load_stage,
    float acc_gate[2][kFp4WarpNTiles][4],
    float acc_up[2][kFp4WarpNTiles][4]) {
    const uint64_t num_stages = k / kFp4BlockK;
    if (num_stages == 0) {
        return;
    }
    load_stage(&stages[0], 0);
    fp4_cp_commit();
    fp4_cp_wait_all();
    __syncthreads();
    for (uint64_t s = 0; s < num_stages; ++s) {
        Stage* cur = &stages[s & 1ull];
        if (s + 1 < num_stages) {
            Stage* nxt = &stages[(s + 1) & 1ull];
            load_stage(nxt, (s + 1) * kFp4BlockK);
            fp4_cp_commit();
        }
        fp4_compute_stage_128<FUSED>(cur, warp_m, warp_n, lane, k,
                                     s * kFp4BlockK, active_m_warps, acc_gate,
                                     acc_up);
        if (s + 1 < num_stages) {
            fp4_cp_wait_all();
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void fp4_epilogue_grouped_gate_up_128(
    const float acc_gate[2][kFp4WarpNTiles][4],
    const float acc_up[2][kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* assignments, uint64_t begin,
    uint64_t count, uint64_t m_start, uint64_t slots, uint64_t rows,
    uint64_t max_intermediate, float* mid, uint64_t block_n,
    unsigned warp_m, unsigned warp_n, unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint64_t colbase = block_n + warp_n * 32u + t * 2u;
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint64_t pos = m_start + warp_m * 32u +
                                 static_cast<unsigned>(msub) * 16u + g +
                                 static_cast<unsigned>(half) * 8u;
            if (pos >= count) {
                continue;
            }
            const uint32_t key = assignments[begin + pos];
            const uint64_t token = static_cast<uint64_t>(key) / slots;
            const float scale = a_row_global[token] * w_scale;
            const int dbase = half == 0 ? 0 : 2;
#pragma unroll
            for (int j = 0; j < kFp4WarpNTiles; ++j) {
                const uint64_t c = colbase + static_cast<unsigned>(j) * 8u;
                if (c < rows) {
                    const float gate = acc_gate[msub][j][dbase] * scale;
                    const float up = acc_up[msub][j][dbase] * scale;
                    mid[static_cast<uint64_t>(key) * max_intermediate + c] =
                        fp4_silu_f32(gate) * up;
                }
                if (c + 1u < rows) {
                    const float gate = acc_gate[msub][j][dbase + 1] * scale;
                    const float up = acc_up[msub][j][dbase + 1] * scale;
                    mid[static_cast<uint64_t>(key) * max_intermediate + c +
                        1u] = fp4_silu_f32(gate) * up;
                }
            }
        }
    }
}

__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_moe_gate_up_grouped_128_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_gate_up,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, float* __restrict__ mid,
    uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    __shared__ Fp4SharedStage128 stages[2];
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * kFp4BlockN;
    WeightDesc weight{};
    uint64_t rows = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, true);
        rows = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_gate_up;
        rows = shared_intermediate;
    }
    if (block_n >= rows) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t k = hidden_size;
    const uint64_t m_stride = static_cast<uint64_t>(gridDim.x) *
                              static_cast<uint64_t>(kFp4BlockM128);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM128;
         m_start < count; m_start += m_stride) {
        const uint64_t remaining_tile = count - m_start;
        int active_m_warps =
            static_cast<int>((remaining_tile + 31u) / 32u);
        if (active_m_warps > 4) {
            active_m_warps = 4;
        }
        if (active_m_warps < 1) {
            active_m_warps = 1;
        }
        float acc_gate[2][kFp4WarpNTiles][4] = {};
        float acc_up[2][kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStage128* st, uint64_t k0) {
            fp4_load_a_stage_grouped_128_impl(
                st, a_codes, a_scales, assignments, begin, m_start, count,
                slots, hidden_size, hidden_size, k0, false, active_m_warps);
            fp4_load_b_stage<true>(st, weight, static_cast<uint32_t>(block_n),
                                   rows, hidden_size, k0);
        };
        fp4_run_k_loop_128<true>(stages, k, warp_m, warp_n, lane,
                                 active_m_warps, loader, acc_gate, acc_up);
        fp4_epilogue_grouped_gate_up_128(
            acc_gate, acc_up, a_global, weight, assignments, begin, count,
            m_start, slots, rows, max_intermediate, mid, block_n, warp_m,
            warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets;
    (void)shared_gate_up; (void)has_shared; (void)num_experts; (void)top_k;
    (void)slots; (void)intermediate; (void)shared_intermediate;
    (void)hidden_size; (void)max_intermediate; (void)mid; (void)group_base;
#endif
}

__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_moe_gate_up_grouped_quant_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_gate_up,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, uint8_t* __restrict__ mid_codes,
    float* __restrict__ mid_group_max, uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    __shared__ Fp4SharedStage stages[2];
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * kFp4BlockN;
    WeightDesc weight{};
    uint64_t rows = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, true);
        rows = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_gate_up;
        rows = shared_intermediate;
    }
    if (block_n >= rows) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t k = hidden_size;
    const uint64_t m_stride =
        static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kFp4BlockM);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM;
         m_start < count; m_start += m_stride) {
        float acc_gate[kFp4WarpNTiles][4] = {};
        float acc_up[kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStage* st, uint64_t k0) {
            fp4_load_a_stage_grouped<false>(
                st, a_codes, a_scales, assignments, begin, m_start, count,
                slots, hidden_size, hidden_size, k0);
            fp4_load_b_stage<true>(st, weight, static_cast<uint32_t>(block_n),
                                   rows, hidden_size, k0);
        };
        fp4_run_k_loop<true>(stages, k, warp_m, warp_n, lane, loader,
                             acc_gate, acc_up);
        fp4_epilogue_grouped_gate_up_quant(
            acc_gate, acc_up, a_global, weight, assignments, begin, count,
            m_start, slots, rows, max_intermediate, mid_codes,
            mid_group_max, block_n, warp_m, warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_gate_up;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)mid_codes; (void)mid_group_max;
    (void)group_base;
#endif
}

__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_moe_gate_up_grouped_quant_128_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_gate_up,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, uint8_t* __restrict__ mid_codes,
    float* __restrict__ mid_group_max, uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    __shared__ Fp4SharedStage128 stages[2];
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * kFp4BlockN;
    WeightDesc weight{};
    uint64_t rows = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, true);
        rows = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_gate_up;
        rows = shared_intermediate;
    }
    if (block_n >= rows) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t k = hidden_size;
    const uint64_t m_stride = static_cast<uint64_t>(gridDim.x) *
                              static_cast<uint64_t>(kFp4BlockM128);
    __shared__ uint32_t tile_keys[kFp4BlockM128];
    __shared__ uint32_t tile_arows[kFp4BlockM128];
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM128;
         m_start < count; m_start += m_stride) {
        if (tid < static_cast<unsigned>(kFp4BlockM128)) {
            uint32_t key = 0u;
            uint32_t arow = 0u;
            const uint64_t pos = m_start + tid;
            if (pos < count) {
                key = assignments[begin + pos];
                arow = key / static_cast<uint32_t>(slots);
            }
            tile_keys[tid] = key;
            tile_arows[tid] = arow;
        }
        __syncthreads();
        const uint64_t remaining_tile = count - m_start;
        int active_m_warps =
            static_cast<int>((remaining_tile + 31u) / 32u);
        if (active_m_warps > 4) {
            active_m_warps = 4;
        }
        if (active_m_warps < 1) {
            active_m_warps = 1;
        }
        float acc_gate[2][kFp4WarpNTiles][4] = {};
        float acc_up[2][kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStage128* st, uint64_t k0) {
            fp4_load_a_stage_grouped_128_pre(
                st, a_codes, a_scales, tile_arows, m_start, count,
                hidden_size, hidden_size, k0, active_m_warps);
            fp4_load_b_stage<true>(st, weight, static_cast<uint32_t>(block_n),
                                   rows, hidden_size, k0);
        };
        fp4_run_k_loop_128<true>(stages, k, warp_m, warp_n, lane,
                                 active_m_warps, loader, acc_gate, acc_up);
        fp4_epilogue_grouped_gate_up_quant_128_vec(
            acc_gate, acc_up, a_global, weight, tile_keys, tile_arows, count,
            m_start, max_intermediate, mid_codes, mid_group_max, block_n,
            warp_m, warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_gate_up;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)mid_codes; (void)mid_group_max;
    (void)group_base;
#endif
}

/* ---- 128x128 gate_up quant kernel (512 threads, dynamic shared) -------- */

template <typename Stage>
__device__ __forceinline__ void fp4_load_a_stage_grouped_128_512(
    Stage* stage, const uint8_t* a_codes, const uint8_t* a_scales,
    const uint32_t* __restrict__ tile_arows, uint64_t m_start, uint64_t count,
    uint64_t a_cols, uint64_t k, uint64_t k0, int active_m_warps) {
    const unsigned tid = threadIdx.x;
    const uint64_t code_row = a_cols >> 1;
    const uint64_t scale_row = a_cols >> 4;
    const uint32_t pos = tid >> 2; /* 0..127 */
    const uint32_t seg = tid & 3u;
    const int active_rows = active_m_warps * 32;
    if (static_cast<int>(pos) < active_rows) {
        const uint64_t local_pos = m_start + pos;
        const bool row_valid = local_pos < count;
        const uint64_t arow = tile_arows[pos];
        const uint64_t byte_off =
            (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
        const bool valid =
            row_valid && (byte_off + 16u <= code_row) && (k0 < k);
        fp4_cp_async_16(&stage->a_codes[pos][seg * 16u],
                        a_codes + arow * code_row + byte_off, valid, a_codes);
    }
    if (tid < static_cast<unsigned>(active_rows)) {
        const uint64_t slocal = m_start + tid;
        const bool srow_valid = slocal < count;
        const uint64_t sarow = tile_arows[tid];
        const uint64_t soff = k0 >> 4;
        const bool svalid =
            srow_valid && (soff + kFp4ScaleStride <= scale_row) && (k0 < k);
        fp4_cp_async_8(&stage->a_scales[tid][0],
                       a_scales + sarow * scale_row + soff, svalid, a_scales);
    }
}

template <bool FUSED>
__device__ __forceinline__ void fp4_load_b_stage_gu128_512(
    Fp4SharedStageGu128* stage, const WeightDesc& weight, uint32_t nbase,
    uint64_t n_out, uint64_t k, uint64_t k0) {
    const unsigned tid = threadIdx.x;
    const uint64_t row_bytes = k >> 1;
    const uint64_t scale_row = k >> 4;
    const unsigned row = tid >> 2; /* 0..127 */
    const unsigned seg = tid & 3u;
    const uint64_t byte_off =
        (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
    const uint64_t n = static_cast<uint64_t>(nbase) + row;
    const bool valid =
        n < n_out && (byte_off + 16u <= row_bytes) && (k0 < k);
    fp4_cp_async_16(&stage->b_codes[0][row][seg * 16u],
                    weight.qdata + n * row_bytes + byte_off, valid,
                    weight.qdata);
    if constexpr (FUSED) {
        const uint64_t up_n = n_out + n;
        fp4_cp_async_16(&stage->b_codes[1][row][seg * 16u],
                        weight.qdata + up_n * row_bytes + byte_off, valid,
                        weight.qdata);
    }
    if (tid < 256u) {
        const unsigned mat = tid >> 7; /* 0 = gate, 1 = up */
        const unsigned scale_tile_row = tid & 127u;
        const uint64_t scale_n =
            static_cast<uint64_t>(nbase) + scale_tile_row;
        const uint64_t scale_off = k0 >> 4;
        const bool scale_valid =
            scale_n < n_out &&
            (scale_off + kFp4ScaleStride <= scale_row) && (k0 < k);
        const uint64_t src_row = mat != 0u ? (n_out + scale_n) : scale_n;
        const uint8_t* scale_base =
            reinterpret_cast<const uint8_t*>(weight.scales);
        fp4_cp_async_8(&stage->b_scales[mat][scale_tile_row][0],
                       scale_base + src_row * scale_row + scale_off,
                       scale_valid, scale_base);
    }
}

__global__ __launch_bounds__(kFp4ThreadsGu128, 1)
void fp4_moe_gate_up_grouped_quant_128n_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_gate_up,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, uint8_t* __restrict__ mid_codes,
    float* __restrict__ mid_group_max, uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    extern __shared__ __align__(16) uint8_t smem[];
    Fp4SharedStageGu128* stages =
        reinterpret_cast<Fp4SharedStageGu128*>(smem);
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n =
        static_cast<uint64_t>(blockIdx.y) * kFp4BlockN128;
    WeightDesc weight{};
    uint64_t rows = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, true);
        rows = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_gate_up;
        rows = shared_intermediate;
    }
    if (block_n >= rows) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 2; /* 0..3 -> 128 M rows */
    const unsigned warp_n = warp & 3u; /* 0..3 -> 128 N cols */
    const uint64_t k = hidden_size;
    const uint64_t m_stride = static_cast<uint64_t>(gridDim.x) *
                              static_cast<uint64_t>(kFp4BlockM128);
    __shared__ uint32_t tile_keys[kFp4BlockM128];
    __shared__ uint32_t tile_arows[kFp4BlockM128];
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM128;
         m_start < count; m_start += m_stride) {
        if (tid < static_cast<unsigned>(kFp4BlockM128)) {
            uint32_t key = 0u;
            uint32_t arow = 0u;
            const uint64_t pos = m_start + tid;
            if (pos < count) {
                key = assignments[begin + pos];
                arow = key / static_cast<uint32_t>(slots);
            }
            tile_keys[tid] = key;
            tile_arows[tid] = arow;
        }
        __syncthreads();
        const uint64_t remaining_tile = count - m_start;
        int active_m_warps =
            static_cast<int>((remaining_tile + 31u) / 32u);
        if (active_m_warps > 4) {
            active_m_warps = 4;
        }
        if (active_m_warps < 1) {
            active_m_warps = 1;
        }
        float acc_gate[2][kFp4WarpNTiles][4] = {};
        float acc_up[2][kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStageGu128* st, uint64_t k0) {
            fp4_load_a_stage_grouped_128_512(
                st, a_codes, a_scales, tile_arows, m_start, count,
                hidden_size, hidden_size, k0, active_m_warps);
            fp4_load_b_stage_gu128_512<true>(
                st, weight, static_cast<uint32_t>(block_n), rows,
                hidden_size, k0);
        };
        fp4_run_k_loop_128<true>(stages, k, warp_m, warp_n, lane,
                                 active_m_warps, loader, acc_gate, acc_up);
        fp4_epilogue_grouped_gate_up_quant_128_vec(
            acc_gate, acc_up, a_global, weight, tile_keys, tile_arows, count,
            m_start, max_intermediate, mid_codes, mid_group_max, block_n,
            warp_m, warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_gate_up;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)mid_codes; (void)mid_group_max;
    (void)group_base;
#endif
}

/* ---- 128x128 down grouped kernel (256 threads, static shared) ---------- */

__device__ __forceinline__ void fp4_load_b_stage_down128(
    Fp4SharedStageDown128* stage, const WeightDesc& weight, uint32_t nbase,
    uint64_t n_out, uint64_t k, uint64_t k0) {
    const unsigned tid = threadIdx.x;
    const uint64_t row_bytes = k >> 1;
    const uint64_t scale_row = k >> 4;
    const uint32_t seg = tid & 3u;
    const uint64_t byte_off =
        (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
    const uint32_t base_pos = tid >> 2;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t pos = base_pos + static_cast<unsigned>(pass) * 64u;
        const uint64_t n = static_cast<uint64_t>(nbase) + pos;
        const bool valid =
            n < n_out && (byte_off + 16u <= row_bytes) && (k0 < k);
        fp4_cp_async_16(&stage->b_codes[pos][seg * 16u],
                        weight.qdata + n * row_bytes + byte_off, valid,
                        weight.qdata);
    }
    if (tid < 128u) {
        const uint64_t scale_n = static_cast<uint64_t>(nbase) + tid;
        const uint64_t scale_off = k0 >> 4;
        const bool scale_valid =
            scale_n < n_out &&
            (scale_off + kFp4ScaleStride <= scale_row) && (k0 < k);
        const uint8_t* scale_base =
            reinterpret_cast<const uint8_t*>(weight.scales);
        fp4_cp_async_8(&stage->b_scales[tid][0],
                       scale_base + scale_n * scale_row + scale_off,
                       scale_valid, scale_base);
    }
}

__device__ __forceinline__ void fp4_compute_down_stage_128n(
    const Fp4SharedStageDown128* stage, unsigned warp_m, unsigned warp_n,
    unsigned lane, uint64_t k, uint64_t k0, int active_m_warps,
    float acc[2][8][4]) {
    if (warp_m >= static_cast<unsigned>(active_m_warps)) {
        return;
    }
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const uint64_t chunk_k = k0 + static_cast<uint64_t>(chunk) * 64u;
        if (chunk_k >= k) {
            break;
        }
        const uint32_t k_byte = static_cast<uint32_t>(chunk) * 32u + t * 4u;
        uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
#pragma unroll
        for (int msub = 0; msub < 2; ++msub) {
            const unsigned arow0 =
                warp_m * 32u + static_cast<unsigned>(msub) * 16u + g;
            const unsigned arow1 = arow0 + 8u;
            a0[msub] = *reinterpret_cast<const uint32_t*>(
                &stage->a_codes[arow0][k_byte]);
            a1[msub] = *reinterpret_cast<const uint32_t*>(
                &stage->a_codes[arow1][k_byte]);
            a2[msub] = *reinterpret_cast<const uint32_t*>(
                &stage->a_codes[arow0][k_byte + 16u]);
            a3[msub] = *reinterpret_cast<const uint32_t*>(
                &stage->a_codes[arow1][k_byte + 16u]);
            const unsigned sfa_row = (t == 1u) ? arow1 : arow0;
            sfa[msub] = *reinterpret_cast<const uint32_t*>(
                &stage->a_scales[sfa_row][static_cast<unsigned>(chunk) * 4u]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned brow =
                warp_n * 64u + static_cast<unsigned>(j) * 8u + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                &stage->b_codes[brow][k_byte]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                &stage->b_codes[brow][k_byte + 16u]);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(
                &stage->b_scales[brow][static_cast<unsigned>(chunk) * 4u]);
#pragma unroll
            for (int msub = 0; msub < 2; ++msub) {
                fp4_mma_m16n8k64(acc[msub][j], a0[msub], a1[msub],
                                 a2[msub], a3[msub], b0, b1, sfa[msub], sfb);
            }
        }
    }
}

__device__ __forceinline__ void fp4_run_k_loop_down128(
    Fp4SharedStageDown128* stages, uint64_t k, unsigned warp_m,
    unsigned warp_n, unsigned lane, int active_m_warps,
    const uint8_t* a_codes, const uint8_t* a_scales, const WeightDesc& weight,
    const uint32_t* assignments, uint64_t begin, uint64_t m_start,
    uint64_t count, uint64_t slots, uint64_t max_intermediate,
    uint32_t block_n, uint64_t hidden_size, int active_rows,
    float acc[2][8][4]) {
    const uint64_t num_stages = k / kFp4BlockK;
    if (num_stages == 0) {
        return;
    }
    auto load_stage = [&](Fp4SharedStageDown128* st, uint64_t k0) {
        fp4_load_a_stage_grouped_128_impl(
            st, a_codes, a_scales, assignments, begin, m_start, count, slots,
            max_intermediate, k, k0, true, active_m_warps);
        fp4_load_b_stage_down128(st, weight, block_n, hidden_size, k, k0);
    };
    (void)active_rows;
    load_stage(&stages[0], 0);
    fp4_cp_commit();
    fp4_cp_wait_all();
    __syncthreads();
    for (uint64_t s = 0; s < num_stages; ++s) {
        Fp4SharedStageDown128* cur = &stages[s & 1ull];
        if (s + 1 < num_stages) {
            Fp4SharedStageDown128* nxt = &stages[(s + 1) & 1ull];
            load_stage(nxt, (s + 1) * kFp4BlockK);
            fp4_cp_commit();
        }
        fp4_compute_down_stage_128n(cur, warp_m, warp_n, lane, k,
                                    s * kFp4BlockK, active_m_warps, acc);
        if (s + 1 < num_stages) {
            fp4_cp_wait_all();
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint32_t fp4_pack_half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    const __half2_raw r = h;
    return static_cast<uint32_t>(r.x) |
           (static_cast<uint32_t>(r.y) << 16);
}

template <typename OutT>
__device__ __forceinline__ void fp4_epilogue_grouped_down_128n(
    const float acc[2][8][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* assignments, uint64_t begin,
    uint64_t count, uint64_t m_start, uint64_t hidden_size, OutT* partial,
    uint64_t block_n, unsigned warp_m, unsigned warp_n, unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const float w_scale = weight.global_scale;
    if constexpr (std::is_same_v<OutT, __half>) {
        /* Each lane packs two adjacent columns; four-lane quads exchange
         * fragments so every lane emits one contiguous 8-byte (4 half)
         * store. A warp store then covers 8 rows x 32 bytes (full sectors)
         * instead of 16-bit partial-sector stores. */
        const unsigned quad_base = lane & ~3u;
        const unsigned src0 = quad_base + 2u * (t & 1u);
        const unsigned src1 = src0 + 1u;
        const bool use_second = t >= 2u;
        const uint64_t col_lane =
            block_n + warp_n * 64u + t * 4u;
#pragma unroll
        for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint64_t pos = m_start + warp_m * 32u +
                                     static_cast<unsigned>(msub) * 16u + g +
                                     static_cast<unsigned>(half) * 8u;
                const bool valid = pos < count;
                uint32_t key = 0u;
                float scale = 0.0f;
                if (valid) {
                    key = assignments[begin + pos];
                    scale = a_row_global[key] * w_scale;
                }
                const int dbase = half == 0 ? 0 : 2;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int j0 = pair * 2;
                    const int j1 = j0 + 1;
                    const uint32_t h0 = fp4_pack_half2_bits(
                        acc[msub][j0][dbase] * scale,
                        acc[msub][j0][dbase + 1] * scale);
                    const uint32_t h1 = fp4_pack_half2_bits(
                        acc[msub][j1][dbase] * scale,
                        acc[msub][j1][dbase + 1] * scale);
                    const uint32_t a0 =
                        __shfl_sync(0xFFFFFFFFu, h0, src0);
                    const uint32_t a1 =
                        __shfl_sync(0xFFFFFFFFu, h0, src1);
                    const uint32_t b0 =
                        __shfl_sync(0xFFFFFFFFu, h1, src0);
                    const uint32_t b1 =
                        __shfl_sync(0xFFFFFFFFu, h1, src1);
                    if (valid) {
                        const uint32_t lo = use_second ? b0 : a0;
                        const uint32_t hi = use_second ? b1 : a1;
                        const uint64_t col =
                            col_lane + static_cast<unsigned>(pair) * 16u;
                        *reinterpret_cast<uint2*>(
                            partial + static_cast<uint64_t>(key) *
                                          hidden_size + col) =
                            make_uint2(lo, hi);
                    }
                }
            }
        }
        return;
    }
    const uint64_t colbase = block_n + warp_n * 64u + t * 2u;
#pragma unroll
    for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint64_t pos = m_start + warp_m * 32u +
                                 static_cast<unsigned>(msub) * 16u + g +
                                 static_cast<unsigned>(half) * 8u;
            if (pos >= count) {
                continue;
            }
            const uint32_t key = assignments[begin + pos];
            const float scale = a_row_global[key] * w_scale;
            const int dbase = half == 0 ? 0 : 2;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint64_t d = colbase + static_cast<unsigned>(j) * 8u;
                if (d < hidden_size) {
                    fp4_store_partial(
                        partial + static_cast<uint64_t>(key) * hidden_size + d,
                        acc[msub][j][dbase] * scale);
                }
                if (d + 1u < hidden_size) {
                    fp4_store_partial(
                        partial + static_cast<uint64_t>(key) * hidden_size + d +
                            1u,
                        acc[msub][j][dbase + 1] * scale);
                }
            }
        }
    }
}

template <typename OutT>
__global__ __launch_bounds__(kFp4Threads, 2)
void fp4_moe_down_grouped_128n_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_down,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, OutT* __restrict__ partial,
    uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    __shared__ Fp4SharedStageDown128 stages[2];
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * 128u;
    WeightDesc weight{};
    uint64_t k = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, false);
        k = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_down;
        k = shared_intermediate;
    }
    if (block_n >= hidden_size) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1; /* 0..3 -> 128 M rows */
    const unsigned warp_n = warp & 1u; /* 0..1 -> 128 N cols */
    const uint64_t m_stride = static_cast<uint64_t>(gridDim.x) *
                              static_cast<uint64_t>(kFp4BlockM128);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM128;
         m_start < count; m_start += m_stride) {
        const uint64_t remaining = count - m_start;
        const uint64_t tile_rows =
            remaining < static_cast<uint64_t>(kFp4BlockM128)
                ? remaining
                : static_cast<uint64_t>(kFp4BlockM128);
        int active_m_warps = static_cast<int>((tile_rows + 31u) / 32u);
        if (active_m_warps < 1) {
            active_m_warps = 1;
        }
        float acc[2][8][4] = {};
        fp4_run_k_loop_down128(stages, k, warp_m, warp_n, lane,
                               active_m_warps, a_codes, a_scales, weight,
                               assignments, begin, m_start, count, slots,
                               max_intermediate, static_cast<uint32_t>(block_n),
                               hidden_size, active_m_warps * 32, acc);
        fp4_epilogue_grouped_down_128n(
            acc, a_global, weight, assignments, begin, count, m_start,
            hidden_size, partial, block_n, warp_m, warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_down;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)partial; (void)group_base;
#endif
}

/* ---- Full-A down kernel: A K-slice resident in shared across all N ------ */

/* 128x128 down stage: 128 A rows and 128 B rows (single matrix). Same size
 * as Fp4SharedStage128, so two stages still fit in 48 KiB static shared. */
struct alignas(16) Fp4DownBStage {
    alignas(16) uint8_t b_codes[128][kFp4CodeStride];
    alignas(8) uint8_t b_scales[128][kFp4ScaleStride];
};
static_assert(sizeof(Fp4DownBStage) == 11264,
              "unexpected FP4 full-A B stage size");

constexpr int kFp4DownFullAStride = 272;      /* 256 code bytes + 16 pad */
constexpr int kFp4DownFullAScaleStride = 32;  /* 32 scale bytes, swizzled */
constexpr size_t kFp4DownFullASharedBytes =
    kFp4BlockM256 * kFp4DownFullAStride +
    kFp4BlockM256 * kFp4DownFullAScaleStride +
    2 * sizeof(Fp4DownBStage);
static_assert(kFp4DownFullASharedBytes == 100352,
              "unexpected FP4 full-A shared size");

template <typename OutT>
__global__ __launch_bounds__(kFp4Threads256, 1)
void fp4_moe_down_full_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_down,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, OutT* __restrict__ partial,
    uint64_t group_base, uint64_t n_begin) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t (*a_codes_shared)[kFp4DownFullAStride] =
        reinterpret_cast<uint8_t (*)[kFp4DownFullAStride]>(smem);
    uint8_t (*a_scales_shared)[kFp4DownFullAScaleStride] =
        reinterpret_cast<uint8_t (*)[kFp4DownFullAScaleStride]>(
            smem + kFp4BlockM256 * kFp4DownFullAStride);
    Fp4DownBStage* b_stages = reinterpret_cast<Fp4DownBStage*>(
        smem + kFp4BlockM256 * kFp4DownFullAStride +
        kFp4BlockM256 * kFp4DownFullAScaleStride);

    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    WeightDesc weight{};
    uint64_t k = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, false);
        k = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_down;
        k = shared_intermediate;
    }
    if (k == 0 || (k % kFp4BlockK) != 0) {
        return;
    }
    if (n_begin != 0) {
        weight.qdata += n_begin * (k >> 1);
        weight.scales = reinterpret_cast<const uint16_t*>(
            reinterpret_cast<const uint8_t*>(weight.scales) +
            n_begin * (k >> 4));
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1; /* 0..7 -> 256 M rows */
    const unsigned warp_n = warp & 1u; /* 0..1 -> 128 N cols */
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;

    const uint64_t code_row = max_intermediate >> 1;
    const uint64_t scale_row = max_intermediate >> 4;
    const uint64_t b_row_bytes = k >> 1;
    const uint64_t b_scale_row = k >> 4;
    const uint32_t code_chunks = static_cast<uint32_t>(k >> 5);
    const uint32_t scale_words = static_cast<uint32_t>(k >> 6);
    const uint64_t num_stages = k / kFp4BlockK;
    const uint64_t n_tiles = hidden_size / 128u;
    const uint64_t m_stride = static_cast<uint64_t>(gridDim.x) *
                              static_cast<uint64_t>(kFp4BlockM256);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM256;
         m_start < count; m_start += m_stride) {
        const uint64_t remaining = count - m_start;
        const uint64_t tile_rows =
            remaining < static_cast<uint64_t>(kFp4BlockM256)
                ? remaining
                : static_cast<uint64_t>(kFp4BlockM256);
        int active_m_warps = static_cast<int>((tile_rows + 31u) / 32u);
        if (active_m_warps < 1) {
            active_m_warps = 1;
        }
        const uint32_t active_rows =
            static_cast<uint32_t>(active_m_warps * 32);
        /* Load the whole K slice of A for this M tile once. */
        const uint32_t code_total = active_rows * code_chunks;
        for (uint32_t idx = tid; idx < code_total; idx += kFp4Threads256) {
            const uint32_t row = idx / code_chunks;
            const uint32_t seg = idx - row * code_chunks;
            const uint64_t local_pos = m_start + row;
            const bool row_valid = local_pos < count;
            const uint32_t key =
                row_valid ? assignments[begin + local_pos] : 0u;
            const uint64_t byte_off =
                static_cast<uint64_t>(seg) * 16u;
            const bool valid =
                row_valid && (byte_off + 16u <= code_row);
            fp4_cp_async_16(&a_codes_shared[row][seg * 16u],
                            a_codes + static_cast<uint64_t>(key) * code_row +
                                byte_off,
                            valid, a_codes);
        }
        const uint32_t scale_total = active_rows * scale_words;
        for (uint32_t idx = tid; idx < scale_total; idx += kFp4Threads256) {
            const uint32_t row = idx / scale_words;
            const uint32_t word = idx - row * scale_words;
            const uint64_t local_pos = m_start + row;
            const bool row_valid = local_pos < count;
            const uint32_t key =
                row_valid ? assignments[begin + local_pos] : 0u;
            const uint64_t byte_off = static_cast<uint64_t>(word) * 4u;
            const bool valid =
                row_valid && (byte_off + 4u <= scale_row);
            const uint32_t value =
                valid ? *reinterpret_cast<const uint32_t*>(
                            a_scales + static_cast<uint64_t>(key) * scale_row +
                            byte_off)
                      : 0u;
            const uint32_t rot =
                (word + row + (row >> 3)) % scale_words;
            *reinterpret_cast<uint32_t*>(
                &a_scales_shared[row][rot * 4u]) = value;
        }
        fp4_cp_commit();
        fp4_cp_wait_all();
        __syncthreads();

        for (uint64_t n_tile = 0; n_tile < n_tiles; ++n_tile) {
            const uint64_t block_n = n_tile * 128u;
            float acc[2][8][4] = {};
            auto load_b = [&](Fp4DownBStage* st, uint64_t k0) {
                const uint32_t row = tid >> 2;
                const uint32_t seg = tid & 3u;
                const uint64_t n = block_n + row;
                const uint64_t byte_off =
                    (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
                const bool valid =
                    n < hidden_size && (byte_off + 16u <= b_row_bytes) &&
                    (k0 < k);
                fp4_cp_async_16(
                    &st->b_codes[row][seg * 16u],
                    weight.qdata + n * b_row_bytes + byte_off, valid,
                    weight.qdata);
                if (tid < 128u) {
                    const uint64_t scale_n = block_n + tid;
                    const uint64_t scale_off = k0 >> 4;
                    const bool svalid =
                        scale_n < hidden_size &&
                        (scale_off + kFp4ScaleStride <= b_scale_row) &&
                        (k0 < k);
                    const uint8_t* scale_base =
                        reinterpret_cast<const uint8_t*>(weight.scales);
                    fp4_cp_async_8(
                        &st->b_scales[tid][0],
                        scale_base + scale_n * b_scale_row + scale_off, svalid,
                        scale_base);
                }
            };
            load_b(&b_stages[0], 0);
            fp4_cp_commit();
            fp4_cp_wait_all();
            __syncthreads();
            for (uint64_t s = 0; s < num_stages; ++s) {
                Fp4DownBStage* cur = &b_stages[s & 1ull];
                if (s + 1 < num_stages) {
                    load_b(&b_stages[(s + 1) & 1ull],
                           (s + 1) * kFp4BlockK);
                    fp4_cp_commit();
                }
                if (warp_m < static_cast<unsigned>(active_m_warps)) {
                    const unsigned row_base = warp_m * 32u;
                    const unsigned col_base = warp_n * 64u;
                    const unsigned matrix = lane >> 3;
                    const unsigned row_in8 = lane & 7u;
                    const unsigned prov_matrix =
                        (lane < 16u) ? (lane >> 3) : 0u;
#pragma unroll
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        const uint64_t kg = s * 2u + chunk;
                        const unsigned lseg_base =
                            static_cast<unsigned>(kg) * 2u;
                        const unsigned pseg =
                            static_cast<unsigned>(chunk) * 2u + prov_matrix;
                        const uint32_t scale_word = static_cast<uint32_t>(kg);
                        uint32_t af[2][4], sfa[2];
#pragma unroll
                        for (int msub = 0; msub < 2; ++msub) {
                            const unsigned arow_addr = row_base +
                                static_cast<unsigned>(msub) * 16u +
                                ((matrix & 1u) ? 8u : 0u) + row_in8;
                            const unsigned lseg =
                                lseg_base + ((matrix >> 1) & 1u);
                            const uint32_t aaddr = fp4_shared_addr(
                                &a_codes_shared[arow_addr][lseg * 16u]);
                            fp4_ldmatrix_x4(af[msub], aaddr);
                            const unsigned arow0 =
                                row_base +
                                static_cast<unsigned>(msub) * 16u + g;
                            const unsigned arow1 = arow0 + 8u;
                            const unsigned sfa_row =
                                (t == 1u) ? arow1 : arow0;
                            const uint32_t sfa_rot =
                                (scale_word + sfa_row + (sfa_row >> 3)) %
                                scale_words;
                            sfa[msub] = *reinterpret_cast<const uint32_t*>(
                                &a_scales_shared[sfa_row][sfa_rot * 4u]);
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const unsigned brow_base =
                                col_base + static_cast<unsigned>(j) * 8u;
                            const unsigned prow = brow_base + row_in8;
                            const uint32_t baddr = fp4_shared_addr(
                                &cur->b_codes[prow][pseg * 16u]);
                            uint32_t b0 = 0u, b1 = 0u;
                            fp4_ldmatrix_x2(b0, b1, baddr);
                            const unsigned brow = brow_base + g;
                            const uint32_t sfb =
                                *reinterpret_cast<const uint32_t*>(
                                    &cur->b_scales[brow]
                                                  [static_cast<unsigned>(chunk) *
                                                   4u]);
#pragma unroll
                            for (int msub = 0; msub < 2; ++msub) {
                                fp4_mma_m16n8k64(
                                    acc[msub][j], af[msub][0], af[msub][1],
                                    af[msub][2], af[msub][3], b0, b1,
                                    sfa[msub], sfb);
                            }
                        }
                    }
                }
                if (s + 1 < num_stages) {
                    fp4_cp_wait_all();
                    __syncthreads();
                }
            }
            fp4_epilogue_grouped_down_128n(
                acc, a_global, weight, assignments, begin, count, m_start,
                hidden_size, partial, block_n, warp_m, warp_n, lane);
            __syncthreads();
        }
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_down;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)partial; (void)group_base; (void)n_begin;
#endif
}

/* ---- 256-row grouped kernels (512 threads, dynamic shared) ------------- */

__device__ __forceinline__ void fp4_load_a_stage_grouped_256(
    Fp4SharedStage256* stage, const uint8_t* a_codes, const uint8_t* a_scales,
    const uint32_t* assignments, uint64_t begin, uint64_t m_start,
    uint64_t count, uint64_t slots, uint64_t a_cols, uint64_t k, uint64_t k0,
    bool key_is_row, int active_rows) {
    const unsigned tid = threadIdx.x;
    const uint64_t code_row = a_cols >> 1;
    const uint64_t scale_row = a_cols >> 4;
    const uint32_t seg = tid & 3u;
    const uint64_t byte_off = (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
    const uint32_t base_pos = tid >> 2;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const unsigned pos = base_pos + static_cast<unsigned>(pass) * 128u;
        if (static_cast<int>(pos) >= active_rows) {
            continue;
        }
        const uint64_t local_pos = m_start + pos;
        const bool row_valid = local_pos < count;
        const uint32_t key =
            row_valid ? assignments[begin + local_pos] : 0u;
        const uint64_t arow =
            key_is_row ? static_cast<uint64_t>(key)
                       : static_cast<uint64_t>(key) / slots;
        const bool valid =
            row_valid && (byte_off + 16u <= code_row) && (k0 < k);
        fp4_cp_async_16(&stage->a_codes[pos][seg * 16u],
                        a_codes + arow * code_row + byte_off, valid, a_codes);
    }
    if (static_cast<int>(tid) < active_rows) {
        const uint64_t slocal = m_start + tid;
        const bool srow_valid = slocal < count;
        const uint32_t skey =
            srow_valid ? assignments[begin + slocal] : 0u;
        const uint64_t sarow =
            key_is_row ? static_cast<uint64_t>(skey)
                       : static_cast<uint64_t>(skey) / slots;
        const uint64_t soff = k0 >> 4;
        const bool svalid =
            srow_valid && (soff + kFp4ScaleStride <= scale_row) && (k0 < k);
        fp4_cp_async_8(&stage->a_scales[tid][0],
                       a_scales + sarow * scale_row + soff, svalid, a_scales);
    }
}

template <bool FUSED>
__device__ __forceinline__ void fp4_load_b_stage_512(
    Fp4SharedStage256* stage, const WeightDesc& weight, uint32_t nbase,
    uint64_t n_out, uint64_t k, uint64_t k0) {
    const unsigned tid = threadIdx.x;
    const uint64_t row_bytes = k >> 1;
    const uint64_t scale_row = k >> 4;
    const uint8_t* scale_base =
        reinterpret_cast<const uint8_t*>(weight.scales);
    if constexpr (FUSED) {
        const unsigned row_in_tile = tid >> 3;
        const unsigned seg = (tid >> 1) & 3u;
        const unsigned mat = tid & 1u;
        const uint64_t byte_off =
            (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
        const uint64_t n = static_cast<uint64_t>(nbase) + row_in_tile;
        const bool valid =
            n < n_out && (byte_off + 16u <= row_bytes) && (k0 < k);
        const uint64_t src_row =
            mat != 0u ? (n_out + n) : n;
        fp4_cp_async_16(&stage->b_codes[mat][row_in_tile][seg * 16u],
                        weight.qdata + src_row * row_bytes + byte_off, valid,
                        weight.qdata);
    } else if (tid < 256u) {
        const unsigned row_in_tile = tid >> 2;
        const unsigned seg = tid & 3u;
        const uint64_t byte_off =
            (k0 >> 1) + static_cast<uint64_t>(seg) * 16u;
        const uint64_t n = static_cast<uint64_t>(nbase) + row_in_tile;
        const bool valid =
            n < n_out && (byte_off + 16u <= row_bytes) && (k0 < k);
        fp4_cp_async_16(&stage->b_codes[0][row_in_tile][seg * 16u],
                        weight.qdata + n * row_bytes + byte_off, valid,
                        weight.qdata);
    }
    const unsigned scale_count = FUSED ? 128u : 64u;
    if (tid < scale_count) {
        const unsigned mat = FUSED ? (tid >> 6) : 0u;
        const unsigned scale_tile_row = tid & 63u;
        const uint64_t scale_n =
            static_cast<uint64_t>(nbase) + scale_tile_row;
        const uint64_t scale_off = k0 >> 4;
        const bool scale_valid =
            scale_n < n_out &&
            (scale_off + kFp4ScaleStride <= scale_row) && (k0 < k);
        const uint64_t src_row =
            mat != 0u ? (n_out + scale_n) : scale_n;
        fp4_cp_async_8(&stage->b_scales[mat][scale_tile_row][0],
                       scale_base + src_row * scale_row + scale_off,
                       scale_valid, scale_base);
    }
}

template <typename OutT>
__device__ __forceinline__ void fp4_epilogue_grouped_down_256(
    const float acc[2][kFp4WarpNTiles][4], const float* a_row_global,
    const WeightDesc& weight, const uint32_t* assignments, uint64_t begin,
    uint64_t count, uint64_t m_start, uint64_t hidden_size, OutT* partial,
    uint64_t block_n, unsigned warp_m, unsigned warp_n, unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint64_t colbase = block_n + warp_n * 32u + t * 2u;
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int msub = 0; msub < 2; ++msub) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint64_t pos = m_start + warp_m * 32u +
                                 static_cast<unsigned>(msub) * 16u + g +
                                 static_cast<unsigned>(half) * 8u;
            if (pos >= count) {
                continue;
            }
            const uint32_t key = assignments[begin + pos];
            const float scale = a_row_global[key] * w_scale;
            const int dbase = half == 0 ? 0 : 2;
#pragma unroll
            for (int j = 0; j < kFp4WarpNTiles; ++j) {
                const uint64_t d = colbase + static_cast<unsigned>(j) * 8u;
                if (d < hidden_size) {
                    fp4_store_partial(
                        partial + static_cast<uint64_t>(key) * hidden_size + d,
                        acc[msub][j][dbase] * scale);
                }
                if (d + 1u < hidden_size) {
                    fp4_store_partial(
                        partial + static_cast<uint64_t>(key) * hidden_size + d +
                            1u,
                        acc[msub][j][dbase + 1] * scale);
                }
            }
        }
    }
}

__global__ __launch_bounds__(kFp4Threads256, 1)
void fp4_moe_gate_up_grouped_quant_256_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_gate_up,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, uint8_t* __restrict__ mid_codes,
    float* __restrict__ mid_group_max, uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    extern __shared__ __align__(16) uint8_t smem[];
    Fp4SharedStage256* stages =
        reinterpret_cast<Fp4SharedStage256*>(smem);
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * kFp4BlockN;
    WeightDesc weight{};
    uint64_t rows = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, true);
        rows = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_gate_up;
        rows = shared_intermediate;
    }
    if (block_n >= rows) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1; /* 0..7 -> 256 M rows */
    const unsigned warp_n = warp & 1u;
    const uint64_t k = hidden_size;
    const uint64_t m_stride = static_cast<uint64_t>(gridDim.x) *
                              static_cast<uint64_t>(kFp4BlockM256);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM256;
         m_start < count; m_start += m_stride) {
        const uint64_t remaining = count - m_start;
        const uint64_t tile_rows =
            remaining < static_cast<uint64_t>(kFp4BlockM256)
                ? remaining
                : static_cast<uint64_t>(kFp4BlockM256);
        int active_m_warps =
            static_cast<int>((tile_rows + 31u) / 32u);
        if (active_m_warps < 1) {
            active_m_warps = 1;
        }
        const int active_rows = active_m_warps * 32;
        float acc_gate[2][kFp4WarpNTiles][4] = {};
        float acc_up[2][kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStage256* st, uint64_t k0) {
            fp4_load_a_stage_grouped_256(
                st, a_codes, a_scales, assignments, begin, m_start, count,
                slots, hidden_size, hidden_size, k0, false, active_rows);
            fp4_load_b_stage_512<true>(st, weight,
                                       static_cast<uint32_t>(block_n), rows,
                                       hidden_size, k0);
        };
        fp4_run_k_loop_128<true>(stages, k, warp_m, warp_n, lane,
                                 active_m_warps, loader, acc_gate, acc_up);
        fp4_epilogue_grouped_gate_up_quant_128(
            acc_gate, acc_up, a_global, weight, assignments, begin, count,
            m_start, slots, rows, max_intermediate, mid_codes,
            mid_group_max, block_n, warp_m, warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_gate_up;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)mid_codes; (void)mid_group_max;
    (void)group_base;
#endif
}

template <typename OutT>
__global__ __launch_bounds__(kFp4Threads256, 1)
void fp4_moe_down_grouped_256_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_global, ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets, WeightDesc shared_down,
    int has_shared, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, OutT* __restrict__ partial,
    uint64_t group_base) {
#if KESTREL_FP4_MMA_DEVICE
    (void)top_k;
    extern __shared__ __align__(16) uint8_t smem[];
    Fp4SharedStage256* stages =
        reinterpret_cast<Fp4SharedStage256*>(smem);
    const uint64_t group = group_base + static_cast<uint64_t>(blockIdx.z);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (group >= groups) {
        return;
    }
    const uint64_t block_n = static_cast<uint64_t>(blockIdx.y) * kFp4BlockN;
    WeightDesc weight{};
    uint64_t k = 0;
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
        weight = fp4_pool_weight_desc(pool, slot, false);
        k = intermediate;
    } else {
        if (has_shared == 0) {
            return;
        }
        weight = shared_down;
        k = shared_intermediate;
    }
    if (block_n >= hidden_size) {
        return;
    }
    const uint64_t begin = offsets[group];
    const uint64_t end = offsets[group + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t m_stride = static_cast<uint64_t>(gridDim.x) *
                              static_cast<uint64_t>(kFp4BlockM256);
    for (uint64_t m_start =
             static_cast<uint64_t>(blockIdx.x) * kFp4BlockM256;
         m_start < count; m_start += m_stride) {
        const uint64_t remaining = count - m_start;
        const uint64_t tile_rows =
            remaining < static_cast<uint64_t>(kFp4BlockM256)
                ? remaining
                : static_cast<uint64_t>(kFp4BlockM256);
        int active_m_warps =
            static_cast<int>((tile_rows + 31u) / 32u);
        if (active_m_warps < 1) {
            active_m_warps = 1;
        }
        const int active_rows = active_m_warps * 32;
        float acc[2][kFp4WarpNTiles][4] = {};
        auto loader = [&](Fp4SharedStage256* st, uint64_t k0) {
            fp4_load_a_stage_grouped_256(
                st, a_codes, a_scales, assignments, begin, m_start, count,
                slots, max_intermediate, k, k0, true, active_rows);
            fp4_load_b_stage_512<false>(st, weight,
                                        static_cast<uint32_t>(block_n),
                                        hidden_size, k, k0);
        };
        fp4_run_k_loop_128<false>(stages, k, warp_m, warp_n, lane,
                                  active_m_warps, loader, acc, acc);
        fp4_epilogue_grouped_down_256(
            acc, a_global, weight, assignments, begin, count, m_start,
            hidden_size, partial, block_n, warp_m, warp_n, lane);
        __syncthreads();
    }
#else
    (void)a_codes; (void)a_scales; (void)a_global; (void)pool;
    (void)expert_slots; (void)assignments; (void)offsets; (void)shared_down;
    (void)has_shared; (void)num_experts; (void)top_k; (void)slots;
    (void)intermediate; (void)shared_intermediate; (void)hidden_size;
    (void)max_intermediate; (void)partial; (void)group_base;
#endif
}

__global__ void fp4_moe_mid_finalize_kernel(
    const float* __restrict__ group_max, uint8_t* __restrict__ mid_scales,
    float* __restrict__ mid_globals, uint64_t rows, uint64_t groups,
    uint64_t shared_groups, uint64_t slots, uint64_t top_k, int has_shared) {
#if KESTREL_FP4_MMA_DEVICE
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * warps;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         row < rows; row += stride) {
        uint64_t row_groups = groups;
        if (slots != top_k) {
            const uint64_t rank = row % slots;
            if (rank >= top_k) {
                if (has_shared == 0 || rank != top_k) {
                    continue;
                }
                row_groups = shared_groups;
                if (row_groups == 0) {
                    continue;
                }
            }
        }
        const float* row_max = group_max + row * groups;
        float local_max = 0.0f;
        for (uint64_t g = lane; g < row_groups; g += 32) {
            local_max = fmaxf(local_max, fp4_finite_or_zero(row_max[g]));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(
                local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
        }
        float global_scale = 1.0f;
        if (local_max > 0.0f) {
            const float candidate =
                local_max / (6.0f * kFp4ActivationTargetMaxScale);
            if (candidate > 0.0f && isfinite(candidate)) {
                global_scale = candidate;
            }
        }
        if (lane == 0u) {
            mid_globals[row] = global_scale;
        }
        const float denominator = 6.0f * global_scale;
        uint8_t* row_scales = mid_scales + row * groups;
        for (uint64_t g = lane; g < row_groups; g += 32) {
            const float gmax = fp4_finite_or_zero(row_max[g]);
            uint8_t scale_byte = 0;
            if (gmax > 0.0f) {
                scale_byte = fp4_f32_to_e4m3(gmax / denominator);
                if (scale_byte == 0u) {
                    scale_byte = 1u;
                }
            }
            row_scales[g] = scale_byte;
        }
    }
#else
    (void)group_max; (void)mid_scales; (void)mid_globals; (void)rows;
    (void)groups; (void)shared_groups; (void)slots; (void)top_k;
    (void)has_shared;
#endif
}

/* ---- Host validation and launch ----------------------------------------- */

inline bool fp4_aligned(const void* ptr, uintptr_t alignment) {
    return ptr != nullptr &&
           (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1u)) == 0;
}

inline KestrelStatus fp4_validate_activation_buffers(
    const void* codes, const void* scales, const float* global, uint64_t rows,
    uint64_t cols) {
    if (rows == 0 || cols == 0 || (cols % kFp4GroupSize) != 0 ||
        !fp4_aligned(codes, 16) || !fp4_aligned(scales, 8) ||
        global == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

inline KestrelStatus fp4_validate_weight(const WeightDesc& weight,
                                         uint64_t k) {
    if (weight.kind != KESTREL_QUANT_NVFP4 || weight.qdata == nullptr ||
        weight.scales == nullptr || k == 0 || (k % kFp4BlockK) != 0 ||
        !std::isfinite(weight.global_scale) || weight.global_scale <= 0.0f ||
        !fp4_aligned(weight.qdata, 16) ||
        !fp4_aligned(weight.scales, 8)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

inline KestrelStatus fp4_validate_pool(const ExpertPoolKernelDesc& pool) {
    if (pool.quant_kind != KESTREL_QUANT_NVFP4 || pool.group_size != 16 ||
        pool.max_slots == 0 || pool.gate_up_data == nullptr ||
        pool.gate_up_scales == nullptr || pool.down_data == nullptr ||
        pool.down_scales == nullptr || pool.gate_up_global_scales == nullptr ||
        pool.down_global_scales == nullptr ||
        !fp4_aligned(pool.gate_up_data, 16) ||
        !fp4_aligned(pool.down_data, 16) ||
        !fp4_aligned(pool.gate_up_scales, 8) ||
        !fp4_aligned(pool.down_scales, 8) ||
        (pool.gate_up_data_bytes % 16u) != 0 ||
        (pool.down_data_bytes % 16u) != 0 ||
        (pool.gate_up_scale_bytes % 8u) != 0 ||
        (pool.down_scale_bytes % 8u) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

/* Chooses how many M-tile worker blocks to launch per expert group. Each
 * worker handles every gridDim.x-th M tile, so any assignment count stays
 * correct while large groups (especially the shared expert) are split across
 * SMs instead of serialising inside one block. */
inline uint64_t fp4_routed_m_splits(uint64_t tokens, uint64_t top_k,
                                    uint64_t num_experts, uint64_t block_m,
                                    uint64_t cap) {
    if (num_experts == 0 || top_k == 0 || block_m == 0) {
        return 1;
    }
    const double avg =
        static_cast<double>(tokens) * static_cast<double>(top_k) /
        static_cast<double>(num_experts);
    const double est =
        avg + 4.0 * std::sqrt(avg) + 1.0;
    uint64_t tiles =
        static_cast<uint64_t>(std::ceil(est / static_cast<double>(block_m)));
    if (tiles < 1u) {
        tiles = 1u;
    }
    if (tiles > cap) {
        tiles = cap;
    }
    return tiles;
}

inline uint64_t fp4_shared_m_splits(uint64_t tokens, uint64_t block_m) {
    if (tokens == 0 || block_m == 0) {
        return 1;
    }
    uint64_t tiles = (tokens + block_m - 1u) / block_m;
    if (tiles < 1u) {
        tiles = 1u;
    }
    if (tiles > 65535u) {
        tiles = 65535u;
    }
    return tiles;
}

}  // namespace

KestrelStatus launch_fp4_quantize_activations(
    const void* input, uint32_t dtype, void* codes, void* scales,
    float* row_global_scales, uint64_t rows, uint64_t cols,
    cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (rows == 0 || cols == 0 || input == nullptr || codes == nullptr ||
        scales == nullptr || row_global_scales == nullptr ||
        (cols % kFp4GroupSize) != 0 ||
        !fp4_aligned(codes, 16) || !fp4_aligned(scales, 8)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (rows > static_cast<uint64_t>(0x7FFFFFFF)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const unsigned grid = static_cast<unsigned>(rows);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            fp4_quantize_kernel<float><<<grid, kFp4Threads, 0, stream>>>(
                static_cast<const float*>(input),
                static_cast<uint8_t*>(codes), static_cast<uint8_t*>(scales),
                row_global_scales, rows, cols);
            break;
        case KESTREL_DTYPE_F16:
            fp4_quantize_kernel<__half><<<grid, kFp4Threads, 0, stream>>>(
                static_cast<const __half*>(input),
                static_cast<uint8_t*>(codes), static_cast<uint8_t*>(scales),
                row_global_scales, rows, cols);
            break;
        case KESTREL_DTYPE_BF16:
            fp4_quantize_kernel<__nv_bfloat16>
                <<<grid, kFp4Threads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(input),
                    static_cast<uint8_t*>(codes),
                    static_cast<uint8_t*>(scales), row_global_scales, rows,
                    cols);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_fp4_gemm(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, WeightDesc weight, void* out,
    uint32_t out_dtype, uint64_t m, uint64_t n, uint64_t k,
    cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (m == 0 || n == 0) {
        return KESTREL_OK;
    }
    if (out == nullptr || a_row_global_scales == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    KestrelStatus status =
        fp4_validate_activation_buffers(a_codes, a_scales, a_row_global_scales,
                                        m, k);
    if (status != KESTREL_OK) {
        return status;
    }
    status = fp4_validate_weight(weight, k);
    if (status != KESTREL_OK) {
        return status;
    }
    const dim3 grid(static_cast<unsigned>((n + kFp4BlockN - 1) / kFp4BlockN),
                    static_cast<unsigned>((m + kFp4BlockM - 1) / kFp4BlockM));
    const auto* codes = static_cast<const uint8_t*>(a_codes);
    const auto* scales = static_cast<const uint8_t*>(a_scales);
    switch (out_dtype) {
        case KESTREL_DTYPE_F32:
            fp4_gemm_contig_kernel<float><<<grid, kFp4Threads, 0, stream>>>(
                codes, scales, a_row_global_scales, weight,
                static_cast<float*>(out), m, n, k);
            break;
        case KESTREL_DTYPE_F16:
            fp4_gemm_contig_kernel<__half><<<grid, kFp4Threads, 0, stream>>>(
                codes, scales, a_row_global_scales, weight,
                static_cast<__half*>(out), m, n, k);
            break;
        case KESTREL_DTYPE_BF16:
            fp4_gemm_contig_kernel<__nv_bfloat16>
                <<<grid, kFp4Threads, 0, stream>>>(
                    codes, scales, a_row_global_scales, weight,
                    static_cast<__nv_bfloat16*>(out), m, n, k);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_fp4_gate_up(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, WeightDesc weight, float* mid,
    uint64_t m, uint64_t intermediate, uint64_t k, cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (m == 0 || intermediate == 0) {
        return KESTREL_OK;
    }
    if (mid == nullptr || a_row_global_scales == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    KestrelStatus status =
        fp4_validate_activation_buffers(a_codes, a_scales, a_row_global_scales,
                                        m, k);
    if (status != KESTREL_OK) {
        return status;
    }
    status = fp4_validate_weight(weight, k);
    if (status != KESTREL_OK) {
        return status;
    }
    const dim3 grid(
        static_cast<unsigned>((intermediate + kFp4BlockN - 1) / kFp4BlockN),
        static_cast<unsigned>((m + kFp4BlockM - 1) / kFp4BlockM));
    fp4_gate_up_contig_kernel<<<grid, kFp4Threads, 0, stream>>>(
        static_cast<const uint8_t*>(a_codes),
        static_cast<const uint8_t*>(a_scales), a_row_global_scales, weight,
        mid, m, intermediate, k);
    return check_kernel_launch();
}

KestrelStatus launch_fp4_moe_gate_up_grouped(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_gate_up, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, float* mid, cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (num_experts == 0 || slots == 0 || hidden_size == 0 ||
        intermediate == 0 || max_intermediate == 0 || mid == nullptr ||
        expert_slots == nullptr || assignments == nullptr ||
        offsets == nullptr || (hidden_size % kFp4BlockK) != 0 ||
        (hidden_size % kFp4GroupSize) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    KestrelStatus status =
        fp4_validate_activation_buffers(a_codes, a_scales, a_row_global_scales,
                                        tokens, hidden_size);
    if (status != KESTREL_OK) {
        return status;
    }
    status = fp4_validate_pool(pool);
    if (status != KESTREL_OK) {
        return status;
    }
    if (has_shared != 0) {
        if (shared_intermediate == 0 || shared_intermediate > max_intermediate ||
            shared_gate_up.kind != KESTREL_QUANT_NVFP4) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = fp4_validate_weight(shared_gate_up, hidden_size);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    if (intermediate > max_intermediate) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    const uint64_t max_rows =
        (has_shared != 0 && shared_intermediate > intermediate)
            ? shared_intermediate
            : intermediate;
    if (groups > 65535u || (max_rows / kFp4BlockN) > 65535u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t n_tiles =
        (max_rows + kFp4BlockN - 1) / kFp4BlockN;
    const uint64_t threshold_tokens =
        (num_experts * 64ull + top_k - 1ull) / (top_k != 0 ? top_k : 1ull);
    const bool use_bm128 = top_k != 0 && tokens >= threshold_tokens;
    const uint64_t block_m = use_bm128 ? kFp4BlockM128 : kFp4BlockM;
    const uint64_t routed_split = fp4_routed_m_splits(
        tokens, top_k, num_experts, block_m, 16);
    const uint64_t shared_split =
        has_shared != 0 ? fp4_shared_m_splits(tokens, block_m) : 1;
    const dim3 routed_grid(static_cast<unsigned>(routed_split),
                           static_cast<unsigned>(n_tiles),
                           static_cast<unsigned>(num_experts));
    const dim3 shared_grid(static_cast<unsigned>(shared_split),
                           static_cast<unsigned>(n_tiles), 1u);
    if (num_experts > 0) {
        if (use_bm128) {
            fp4_moe_gate_up_grouped_128_kernel
                <<<routed_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid, 0);
        } else {
            fp4_moe_gate_up_grouped_kernel
                <<<routed_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid, 0);
        }
    }
    if (has_shared != 0) {
        if (use_bm128) {
            fp4_moe_gate_up_grouped_128_kernel
                <<<shared_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid, num_experts);
        } else {
            fp4_moe_gate_up_grouped_kernel
                <<<shared_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid, num_experts);
        }
    }
    return check_kernel_launch();
}

namespace {
template <typename OutT>
KestrelStatus fp4_moe_down_grouped_launch(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_down, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, OutT* partial, uint64_t n_begin,
    cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (num_experts == 0 || slots == 0 || hidden_size == 0 ||
        partial == nullptr || expert_slots == nullptr ||
        assignments == nullptr || offsets == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((max_intermediate % kFp4BlockK) != 0 ||
        (intermediate % kFp4BlockK) != 0 ||
        (hidden_size % kFp4BlockK) != 0 ||
        (n_begin % 128ull) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    KestrelStatus status =
        fp4_validate_activation_buffers(a_codes, a_scales, a_row_global_scales,
                                        tokens * slots, max_intermediate);
    if (status != KESTREL_OK) {
        return status;
    }
    status = fp4_validate_pool(pool);
    if (status != KESTREL_OK) {
        return status;
    }
    if (has_shared != 0) {
        if (shared_intermediate == 0 ||
            (shared_intermediate % kFp4BlockK) != 0 ||
            shared_intermediate > max_intermediate ||
            shared_down.kind != KESTREL_QUANT_NVFP4) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = fp4_validate_weight(shared_down, shared_intermediate);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    if (groups > 65535u || (hidden_size / kFp4BlockN) > 65535u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const bool downs_128n =
        (hidden_size % 128ull) == 0 && (intermediate % 128ull) == 0 &&
        (has_shared == 0 || (shared_intermediate % 128ull) == 0);
    bool downs_full = false;
    if (downs_128n) {
        static thread_local DynamicSharedKernelCache full_cache{};
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(
                fp4_moe_down_full_kernel<OutT>),
            kFp4DownFullASharedBytes,
            current_device_max_dynamic_shared_bytes(), &full_cache);
        if (shared_status == KESTREL_OK) {
            downs_full = true;
        } else if (shared_status != KESTREL_ERR_UNSUPPORTED) {
            return shared_status;
        }
    }
    if (downs_full) {
        const uint64_t routed_split = fp4_routed_m_splits(
            tokens, top_k, num_experts, kFp4BlockM256, 8);
        const uint64_t shared_split = has_shared == 0
            ? 1
            : fp4_shared_m_splits(tokens, kFp4BlockM256);
        const dim3 routed_grid(static_cast<unsigned>(routed_split), 1u,
                               static_cast<unsigned>(num_experts));
        const dim3 shared_grid(static_cast<unsigned>(shared_split), 1u, 1u);
        if (num_experts > 0) {
            fp4_moe_down_full_kernel<OutT>
                <<<routed_grid, kFp4Threads256,
                   kFp4DownFullASharedBytes, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_down, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, partial, 0, n_begin);
        }
        if (has_shared != 0) {
            fp4_moe_down_full_kernel<OutT>
                <<<shared_grid, kFp4Threads256,
                   kFp4DownFullASharedBytes, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_down, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, partial, num_experts, n_begin);
        }
        return check_kernel_launch();
    }
    if (n_begin != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t block_m = downs_128n ? kFp4BlockM128 : kFp4BlockM;
    const uint64_t n_tiles = downs_128n
        ? (hidden_size + 127ull) / 128ull
        : (hidden_size + kFp4BlockN - 1) / kFp4BlockN;
    const uint64_t routed_split =
        fp4_routed_m_splits(tokens, top_k, num_experts, block_m, 8);
    const uint64_t shared_split = has_shared == 0
        ? 1
        : fp4_shared_m_splits(tokens, block_m);
    const dim3 routed_grid(static_cast<unsigned>(routed_split),
                           static_cast<unsigned>(n_tiles),
                           static_cast<unsigned>(num_experts));
    const dim3 shared_grid(static_cast<unsigned>(shared_split),
                           static_cast<unsigned>(n_tiles), 1u);
    if (num_experts > 0) {
        if (downs_128n) {
            fp4_moe_down_grouped_128n_kernel<OutT>
                <<<routed_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_down, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, partial, 0);
        } else {
            fp4_moe_down_grouped_kernel<OutT>
                <<<routed_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_down, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, partial, 0);
        }
    }
    if (has_shared != 0) {
        if (downs_128n) {
            fp4_moe_down_grouped_128n_kernel<OutT>
                <<<shared_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_down, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, partial, num_experts);
        } else {
            fp4_moe_down_grouped_kernel<OutT>
                <<<shared_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_down, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, partial, num_experts);
        }
    }
    return check_kernel_launch();
}
}  // namespace

KestrelStatus launch_fp4_moe_down_grouped(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_down, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, float* partial, cudaStream_t stream) {
    return fp4_moe_down_grouped_launch<float>(
        a_codes, a_scales, a_row_global_scales, pool, expert_slots,
        assignments, offsets, shared_down, has_shared, tokens, num_experts,
        top_k, slots, intermediate, shared_intermediate, hidden_size,
        max_intermediate, partial, 0, stream);
}

KestrelStatus launch_fp4_moe_down_grouped_half(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_down, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, void* partial, cudaStream_t stream) {
    return fp4_moe_down_grouped_launch<__half>(
        a_codes, a_scales, a_row_global_scales, pool, expert_slots,
        assignments, offsets, shared_down, has_shared, tokens, num_experts,
        top_k, slots, intermediate, shared_intermediate, hidden_size,
        max_intermediate, static_cast<__half*>(partial), 0, stream);
}

KestrelStatus launch_fp4_moe_down_grouped_half_slice(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_down, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, void* partial, uint64_t n_begin,
    cudaStream_t stream) {
    return fp4_moe_down_grouped_launch<__half>(
        a_codes, a_scales, a_row_global_scales, pool, expert_slots,
        assignments, offsets, shared_down, has_shared, tokens, num_experts,
        top_k, slots, intermediate, shared_intermediate, hidden_size,
        max_intermediate, static_cast<__half*>(partial), n_begin, stream);
}

KestrelStatus launch_fp4_moe_gate_up_grouped_quant(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_gate_up, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, uint8_t* mid_codes, float* mid_group_max,
    cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (num_experts == 0 || slots == 0 || top_k == 0 ||
        hidden_size == 0 || intermediate == 0 || max_intermediate == 0 ||
        intermediate != max_intermediate || mid_codes == nullptr ||
        mid_group_max == nullptr || expert_slots == nullptr ||
        assignments == nullptr || offsets == nullptr ||
        (hidden_size % kFp4BlockK) != 0 ||
        (intermediate % kFp4BlockN) != 0 ||
        (intermediate % kFp4GroupSize) != 0 ||
        !fp4_aligned(mid_codes, 16)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    KestrelStatus status =
        fp4_validate_activation_buffers(a_codes, a_scales, a_row_global_scales,
                                        tokens, hidden_size);
    if (status != KESTREL_OK) {
        return status;
    }
    status = fp4_validate_pool(pool);
    if (status != KESTREL_OK) {
        return status;
    }
    if (has_shared != 0) {
        if (shared_intermediate == 0 ||
            shared_intermediate > max_intermediate ||
            (shared_intermediate % kFp4BlockN) != 0 ||
            shared_gate_up.kind != KESTREL_QUANT_NVFP4) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = fp4_validate_weight(shared_gate_up, hidden_size);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    const uint64_t groups = num_experts + (has_shared != 0 ? 1u : 0u);
    const uint64_t max_rows =
        (has_shared != 0 && shared_intermediate > intermediate)
            ? shared_intermediate
            : intermediate;
    if (groups > 65535u || (max_rows / kFp4BlockN) > 65535u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t threshold_tokens =
        (num_experts * 64ull + top_k - 1ull) / top_k;
    const bool routed_128 = tokens >= threshold_tokens;
    const bool shared_128 = has_shared != 0 && tokens >= 65u;
    const bool gu128_ok = false;
    static thread_local DynamicSharedKernelCache gu_128n_cache{};
    const size_t gu_128n_smem = 2u * sizeof(Fp4SharedStageGu128);
    bool use_gu128n = false;
    if (gu128_ok && (routed_128 || shared_128)) {
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(
                fp4_moe_gate_up_grouped_quant_128n_kernel),
            gu_128n_smem, current_device_max_dynamic_shared_bytes(),
            &gu_128n_cache);
        if (shared_status == KESTREL_OK) {
            use_gu128n = true;
        } else if (shared_status != KESTREL_ERR_UNSUPPORTED) {
            return shared_status;
        }
    }
    const bool routed_gu128n = use_gu128n && routed_128;
    const bool shared_gu128n = use_gu128n && shared_128;
    const uint64_t routed_block_m =
        routed_128 ? kFp4BlockM128 : kFp4BlockM;
    const uint64_t shared_block_m =
        shared_128 ? kFp4BlockM128 : kFp4BlockM;
    const uint64_t routed_split = fp4_routed_m_splits(
        tokens, top_k, num_experts, routed_block_m, 16);
    const uint64_t shared_split =
        has_shared != 0 ? fp4_shared_m_splits(tokens, shared_block_m) : 1;
    const uint64_t routed_n_tiles = routed_gu128n
        ? (max_rows + kFp4BlockN128 - 1) / kFp4BlockN128
        : (max_rows + kFp4BlockN - 1) / kFp4BlockN;
    const uint64_t shared_n_tiles = shared_gu128n
        ? (max_rows + kFp4BlockN128 - 1) / kFp4BlockN128
        : (max_rows + kFp4BlockN - 1) / kFp4BlockN;
    const dim3 routed_grid(static_cast<unsigned>(routed_split),
                           static_cast<unsigned>(routed_n_tiles),
                           static_cast<unsigned>(num_experts));
    const dim3 shared_grid(static_cast<unsigned>(shared_split),
                           static_cast<unsigned>(shared_n_tiles), 1u);
    if (num_experts > 0) {
        if (routed_gu128n) {
            fp4_moe_gate_up_grouped_quant_128n_kernel
                <<<routed_grid, kFp4ThreadsGu128, gu_128n_smem, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid_codes, mid_group_max, 0);
        } else if (routed_128) {
            fp4_moe_gate_up_grouped_quant_128_kernel
                <<<routed_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid_codes, mid_group_max, 0);
        } else {
            fp4_moe_gate_up_grouped_quant_kernel
                <<<routed_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid_codes, mid_group_max, 0);
        }
    }
    if (has_shared != 0) {
        if (shared_gu128n) {
            fp4_moe_gate_up_grouped_quant_128n_kernel
                <<<shared_grid, kFp4ThreadsGu128, gu_128n_smem, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid_codes, mid_group_max, num_experts);
        } else if (shared_128) {
            fp4_moe_gate_up_grouped_quant_128_kernel
                <<<shared_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid_codes, mid_group_max, num_experts);
        } else {
            fp4_moe_gate_up_grouped_quant_kernel
                <<<shared_grid, kFp4Threads, 0, stream>>>(
                    static_cast<const uint8_t*>(a_codes),
                    static_cast<const uint8_t*>(a_scales),
                    a_row_global_scales, pool, expert_slots, assignments,
                    offsets, shared_gate_up, has_shared, num_experts, top_k,
                    slots, intermediate, shared_intermediate, hidden_size,
                    max_intermediate, mid_codes, mid_group_max, num_experts);
        }
    }
    return check_kernel_launch();
}

KestrelStatus launch_fp4_moe_mid_finalize(
    const float* group_max, uint8_t* mid_scales, float* mid_globals,
    uint64_t tokens, uint64_t slots, uint64_t top_k,
    uint64_t shared_intermediate, uint64_t max_intermediate, int has_shared,
    cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (group_max == nullptr || mid_scales == nullptr ||
        mid_globals == nullptr || slots == 0 || top_k == 0 ||
        top_k > slots || max_intermediate == 0 ||
        (max_intermediate % kFp4GroupSize) != 0 ||
        !fp4_aligned(mid_scales, 8)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (has_shared != 0 &&
        (shared_intermediate == 0 || shared_intermediate > max_intermediate ||
         (shared_intermediate % kFp4GroupSize) != 0)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t rows = tokens * slots;
    if (rows > static_cast<uint64_t>(0x7FFFFFFF)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t groups = max_intermediate / kFp4GroupSize;
    const uint64_t shared_groups = shared_intermediate / kFp4GroupSize;
    const uint64_t warps = 8;
    const uint64_t blocks = (rows + warps - 1) / warps;
    const unsigned grid = static_cast<unsigned>(
        blocks > 65535u ? 65535u : blocks);
    fp4_moe_mid_finalize_kernel<<<grid, 256, 0, stream>>>(
        group_max, mid_scales, mid_globals, rows, groups, shared_groups, slots,
        top_k, has_shared);
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia
