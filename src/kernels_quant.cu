#include "kernels.h"

#include "kernels_common.cuh"
#include "nvfp4_mma.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace kestrel_nvidia {

namespace {

constexpr int kGemvThreads = 128;
constexpr int kGemvWarps = kGemvThreads / 32;
constexpr uint64_t kMaxSharedCols = 8192;

constexpr int kTileK = 32;
constexpr int kTilePad = 4;

// A lane reads one complete NVFP4 scale group. Apply both scales before
// the FP32 dot product. Four independent accumulators shorten the FMA
// dependency chain. The reduction order differs from the scalar path.
template <typename T>
__device__ __forceinline__ float nvfp4_group_dot(const T* a, WeightDesc weight,
                                                  uint64_t row, uint64_t k,
                                                  unsigned lane) {
    const auto* codes = reinterpret_cast<const uint2*>(weight.qdata + row * (k >> 1));
    const auto* scales = reinterpret_cast<const uint8_t*>(weight.scales) + row * (k >> 4);
    float sum = 0.0f;
    for (uint64_t group = lane; group < (k >> 4); group += 32) {
        const uint2 packed = codes[group];
        const float scale = native_decode_e4m3(scales[group]);
        float parts[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float q[4], x[4];
            const uint32_t word = i < 2 ? packed.x : packed.y;
            native_e2m1_quad(word >> ((i & 1) * 16), q);
            load_vec_as_float<T, 4>(a + group * 16 + 4 * i, x);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                parts[j] = fmaf((q[j] * scale) * weight.global_scale, x[j], parts[j]);
            }
        }
        const float dot = (parts[0] + parts[2]) + (parts[1] + parts[3]);
        sum += dot;
    }
    return sum;
}

/* Quantized GEMV: one warp per output row, lanes sweep the row one column
 * per lane stride-32 so shared activation loads are bank-conflict-free and
 * weight bytes/scales are coalesced/broadcast. */
template <typename T, bool Nvfp4 = false>
__global__ void gemm_quant_gemv_kernel(const T* __restrict__ a,
                                       WeightDesc weight,
                                       T* __restrict__ c,
                                       const T* __restrict__ bias,
                                       int has_bias,
                                       uint64_t n,
                                       uint64_t k,
                                       float alpha,
                                       float beta,
                                       int use_shared) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* shared_x = reinterpret_cast<float*>(smem_raw);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (use_shared != 0) {
        for (uint64_t col = tid; col < k; col += blockDim.x) {
            shared_x[col] = to_float(a[col]);
        }
        __syncthreads();
    }
    for (uint64_t row =
             static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp;
         row < n;
         row += static_cast<uint64_t>(gridDim.x) * kGemvWarps) {
        float sum = 0.0f;
        if constexpr (Nvfp4) {
            sum = nvfp4_group_dot(a, weight, row, k, lane);
        } else if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
            const uint64_t groups = k >> 5;
            const uint8_t* row_bytes = weight.qdata + row * (k >> 1);
            const uint16_t* row_scales = weight.scales + row * groups;
            for (uint64_t group = 0; group < groups; ++group) {
                const uint64_t col = (group << 5) + lane;
                const uint8_t byte =
                    row_bytes[(group << 4) + (lane >> 1)];
                const uint32_t nibble =
                    (lane & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                const float q = int4_nibble_to_f32(nibble);
                const float scale = f16_bits_to_f32(row_scales[group]);
                const float xv = use_shared != 0
                                     ? shared_x[col]
                                     : to_float(a[col]);
                sum = fmaf(q * scale, xv, sum);
            }
        } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
            const int8_t* row_data =
                reinterpret_cast<const int8_t*>(weight.qdata) + row * k;
            for (uint64_t col = lane; col < k; col += 32) {
                const float q = static_cast<float>(row_data[col]);
                const float xv = use_shared != 0
                                     ? shared_x[col]
                                     : to_float(a[col]);
                sum = fmaf(q, xv, sum);
            }
            if (k > 0) {
                sum *= f16_bits_to_f32(weight.scales[row]);
            }
        } else if (native_device_is_weight_codec(weight.kind)) {
            for (uint64_t col = lane; col < k; col += 32) {
                const float xv = use_shared != 0
                                     ? shared_x[col]
                                     : to_float(a[col]);
                sum = fmaf(native_weight_at(weight, row, col, k), xv, sum);
            }
        } else {
            const float* row_values = weight.values + row * k;
            for (uint64_t col = lane; col < k; col += 32) {
                const float xv = use_shared != 0
                                     ? shared_x[col]
                                     : to_float(a[col]);
                sum = fmaf(row_values[col], xv, sum);
            }
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            double value = static_cast<double>(alpha) *
                           static_cast<double>(sum);
            if (beta != 0.0f) {
                value += static_cast<double>(beta) *
                         static_cast<double>(to_float(c[row]));
            }
            if (has_bias != 0) {
                value += static_cast<double>(to_float(bias[row]));
            }
            store_float(c + row, static_cast<float>(value));
        }
    }
}

/* Register-blocked quantized GEMM: canonical W4/W8 weight tiles are decoded
 * once per K stage into transposed shared tiles with vectorized row-chunk
 * loads, then each thread computes a RowsPerThread x ColsPerThread output
 * block with float4 shared reads and f32 outer-product accumulation. The
 * block tile is TileM x TileN x kTileK with `BlockThreads` (a warp owns
 * ColsPerThread-per-lane columns so shared loads stay bank-conflict-free). */
template <typename T, int TileM, int TileN, int RowsPerThread,
          int ColsPerThread, int BlockThreads>
__global__ void gemm_quant_tiled_kernel(const T* __restrict__ a,
                                        WeightDesc weight,
                                        T* __restrict__ c,
                                        const T* __restrict__ bias,
                                        int has_bias,
                                        uint64_t m,
                                        uint64_t n,
                                        uint64_t k,
                                        float alpha,
                                        float beta) {
    static_assert(RowsPerThread % 4 == 0,
                  "RowsPerThread must be a multiple of 4");
    static_assert(ColsPerThread == 1 || ColsPerThread == 2 ||
                      ColsPerThread == 4,
                  "ColsPerThread must be 1, 2, or 4");
    static_assert(BlockThreads ==
                      (TileM / RowsPerThread) * (TileN / ColsPerThread),
                  "block thread count must cover the output tile");
    constexpr unsigned kThreadCols = TileN / ColsPerThread;
    constexpr unsigned kWeightChunks = kTileK / 8;
    constexpr unsigned kWeightTasks = TileN * kWeightChunks;
    constexpr int kWeightPasses =
        (kWeightTasks + BlockThreads - 1) / BlockThreads;
    __shared__ __align__(16) float a_tile[kTileK][TileM + kTilePad];
    __shared__ __align__(16) float w_tile[kTileK][TileN + kTilePad];
    const unsigned tid = threadIdx.x;
    const unsigned row_thread = tid / kThreadCols;
    const unsigned col_thread = tid % kThreadCols;
    const unsigned r_base = row_thread * RowsPerThread;
    const unsigned c_base = col_thread * ColsPerThread;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * TileN;
    const uint64_t m_start =
        static_cast<uint64_t>(blockIdx.y) * TileM;
    const uint64_t m_step =
        static_cast<uint64_t>(gridDim.y) * TileM;
    const uint64_t groups = k >> 5;
    for (uint64_t m0 = m_start; m0 < m; m0 += m_step) {
        float acc[RowsPerThread][ColsPerThread];
#pragma unroll
        for (int i = 0; i < RowsPerThread; ++i) {
#pragma unroll
            for (int j = 0; j < ColsPerThread; ++j) {
                acc[i][j] = 0.0f;
            }
        }
        for (uint64_t k0 = 0; k0 < k; k0 += kTileK) {
            for (unsigned idx = tid; idx < TileM * kTileK;
                 idx += BlockThreads) {
                const unsigned r = idx / kTileK;
                const unsigned kk = idx % kTileK;
                const uint64_t gm = m0 + r;
                const uint64_t gk = k0 + kk;
                float value = 0.0f;
                if (gm < m && gk < k) {
                    value = to_float(a[gm * k + gk]);
                }
                a_tile[kk][r] = value;
            }
#pragma unroll
            for (int pass = 0; pass < kWeightPasses; ++pass) {
                const unsigned task = tid + pass * BlockThreads;
                if (task >= kWeightTasks) {
                    continue;
                }
                const unsigned w_row = task / kWeightChunks;
                const unsigned w_chunk = task % kWeightChunks;
                const uint64_t w_n = n0 + w_row;
                const bool w_row_valid = w_n < n;
                float wvals[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    wvals[j] = 0.0f;
                }
                if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
                    if (w_row_valid) {
                        const uint8_t* row_bytes =
                            weight.qdata + w_n * (k >> 1);
                        const uint64_t byte_off =
                            (k0 >> 1) +
                            static_cast<uint64_t>(w_chunk) * 4;
                        const uint8_t* p = row_bytes + byte_off;
                        uint32_t packed = 0;
                        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
                            packed =
                                *reinterpret_cast<const uint32_t*>(p);
                        } else {
                            packed =
                                static_cast<uint32_t>(p[0]) |
                                (static_cast<uint32_t>(p[1]) << 8) |
                                (static_cast<uint32_t>(p[2]) << 16) |
                                (static_cast<uint32_t>(p[3]) << 24);
                        }
                        const float scale = f16_bits_to_f32(
                            weight.scales[w_n * groups + (k0 >> 5)]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t nibble =
                                (packed >> (4 * j)) & 0x0Fu;
                            wvals[j] =
                                int4_nibble_to_f32(nibble) * scale;
                        }
                    }
                } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
                    const uint64_t col0 =
                        k0 + static_cast<uint64_t>(w_chunk) * 8;
                    if (w_row_valid && col0 < k) {
                        const int8_t* row_data =
                            reinterpret_cast<const int8_t*>(weight.qdata) +
                            w_n * k;
                        const float scale =
                            f16_bits_to_f32(weight.scales[w_n]);
                        if (col0 + 8 <= k) {
                            if ((reinterpret_cast<uintptr_t>(
                                     row_data + col0) &
                                 7u) == 0) {
                                alignas(8) int8_t tmp[8];
                                *reinterpret_cast<uint2*>(tmp) =
                                    *reinterpret_cast<const uint2*>(
                                        row_data + col0);
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    wvals[j] =
                                        static_cast<float>(tmp[j]) *
                                        scale;
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    wvals[j] = static_cast<float>(
                                                   row_data[col0 + j]) *
                                               scale;
                                }
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                if (col0 + j < k) {
                                    wvals[j] = static_cast<float>(
                                                   row_data[col0 + j]) *
                                               scale;
                                }
                            }
                        }
                    }
                } else if (w_row_valid) {
                    const uint64_t col0 =
                        k0 + static_cast<uint64_t>(w_chunk) * 8;
                    if (weight.kind == KESTREL_QUANT_NVFP4 && col0 < k &&
                        (reinterpret_cast<uintptr_t>(weight.qdata) & 3u) == 0) {
                        // NVFP4 rows are aligned to 16 columns. Each group
                        // of eight stays inside one scale block.
                        const uint64_t pos = w_n * k + col0;
                        const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                            weight.qdata + (pos >> 1));
                        const auto* scales = reinterpret_cast<const uint8_t*>(weight.scales);
                        const float scale = native_decode_e4m3(scales[pos >> 4]);
                        native_e2m1_quad(packed, wvals);
                        native_e2m1_quad(packed >> 16u, wvals + 4);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            wvals[j] = (wvals[j] * scale) * weight.global_scale;
                        }
                    } else if (native_device_is_weight_codec(weight.kind)) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (col0 + j < k) {
                                wvals[j] = native_weight_at(
                                    weight, w_n, col0 + j, k);
                            }
                        }
                    } else {
                        const float* row_values = weight.values + w_n * k;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (col0 + j < k) {
                                wvals[j] = row_values[col0 + j];
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w_tile[w_chunk * 8 + j][w_row] = wvals[j];
                }
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < kTileK; ++kk) {
                float wv[ColsPerThread];
                if constexpr (ColsPerThread == 4) {
                    const float4 packed = *reinterpret_cast<const float4*>(
                        &w_tile[kk][c_base]);
                    wv[0] = packed.x;
                    wv[1] = packed.y;
                    wv[2] = packed.z;
                    wv[3] = packed.w;
                } else if constexpr (ColsPerThread == 2) {
                    const float2 packed = *reinterpret_cast<const float2*>(
                        &w_tile[kk][c_base]);
                    wv[0] = packed.x;
                    wv[1] = packed.y;
                } else {
                    wv[0] = w_tile[kk][c_base];
                }
#pragma unroll
                for (int ig = 0; ig < RowsPerThread; ig += 4) {
                    const float4 packed = *reinterpret_cast<const float4*>(
                        &a_tile[kk][r_base + ig]);
                    const float av[4] = {packed.x, packed.y, packed.z,
                                         packed.w};
#pragma unroll
                    for (int ii = 0; ii < 4; ++ii) {
#pragma unroll
                        for (int j = 0; j < ColsPerThread; ++j) {
                            acc[ig + ii][j] =
                                fmaf(av[ii], wv[j], acc[ig + ii][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        const uint64_t row_base = m0 + r_base;
        const uint64_t col_base = n0 + c_base;
#pragma unroll
        for (int i = 0; i < RowsPerThread; ++i) {
            const uint64_t row = row_base + i;
            if (row >= m) {
                continue;
            }
#pragma unroll
            for (int j = 0; j < ColsPerThread; ++j) {
                const uint64_t col = col_base + j;
                if (col >= n) {
                    continue;
                }
                const size_t index = static_cast<size_t>(row * n + col);
                double value = static_cast<double>(alpha) *
                               static_cast<double>(acc[i][j]);
                if (beta != 0.0f) {
                    value += static_cast<double>(beta) *
                             static_cast<double>(to_float(c[index]));
                }
                if (has_bias != 0) {
                    value += static_cast<double>(to_float(bias[col]));
                }
                store_float(c + index, static_cast<float>(value));
            }
        }
    }
}

GemmTileShape choose_gemm_quant_tile(uint64_t m,
                                     uint64_t n,
                                     uint64_t k) {
    (void)k;
    if (m <= 16) {
        return kGemmTile16x64;
    }
    if (m <= 32) {
        return kGemmTile32x64;
    }
    const uint64_t sm_count = current_device_sm_count();
    if (m <= 64) {
        if (n <= 1024) {
            return kGemmTile32x64;
        }
        const uint64_t blocks_64x128 = gemm_tile_blocks(m, n, 64, 128);
        if (n >= 2048 && gemm_tile_fits_device(blocks_64x128, sm_count)) {
            return kGemmTile64x128;
        }
        const uint64_t blocks_64x64 = gemm_tile_blocks(m, n, 64, 64);
        if (sm_count != 0 && blocks_64x64 < sm_count &&
            gemm_tile_blocks(m, n, 32, 64) >= sm_count) {
            return kGemmTile32x64;
        }
        return kGemmTile64x64;
    }
    if (m < 128) {
        const uint64_t blocks_64x128 = gemm_tile_blocks(m, n, 64, 128);
        if (n >= 2048 && gemm_tile_fits_device(blocks_64x128, sm_count)) {
            return kGemmTile64x128;
        }
        const uint64_t blocks_64x64 = gemm_tile_blocks(m, n, 64, 64);
        if (sm_count != 0 && blocks_64x64 < sm_count &&
            gemm_tile_blocks(m, n, 32, 64) >= sm_count) {
            return kGemmTile32x64;
        }
        return kGemmTile64x64;
    }
    if (m >= 512 && n >= 2048 &&
        gemm_tile_fits_device(gemm_tile_blocks(m, n, 128, 128), sm_count)) {
        return kGemmTile128x128;
    }
    if (gemm_tile_fits_device(gemm_tile_blocks(m, n, 128, 64), sm_count)) {
        return kGemmTile128x64;
    }
    if (gemm_tile_fits_device(gemm_tile_blocks(m, n, 64, 64), sm_count)) {
        return kGemmTile64x64;
    }
    return kGemmTile32x64;
}

template <typename T, int TileM, int TileN, int RowsPerThread,
          int ColsPerThread, int BlockThreads>
KestrelStatus launch_gemm_quant_tile(const WeightDesc& weight,
                                    const void* a,
                                    void* c,
                                    const void* bias,
                                    int has_bias,
                                    uint64_t m,
                                    uint64_t n,
                                    uint64_t k,
                                    float alpha,
                                    float beta,
                                    cudaStream_t stream) {
    const uint64_t n_tiles = (n + TileN - 1) / TileN;
    if (n_tiles == 0 || n_tiles > 0x7FFFFFFFu) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t m_tiles = (m + TileM - 1) / TileM;
    const unsigned grid_y =
        m_tiles > 65535u ? 65535u : static_cast<unsigned>(m_tiles);
    const dim3 grid(static_cast<unsigned>(n_tiles), grid_y);
    gemm_quant_tiled_kernel<T, TileM, TileN, RowsPerThread, ColsPerThread,
                            BlockThreads><<<grid, BlockThreads, 0, stream>>>(
        static_cast<const T*>(a), weight, static_cast<T*>(c),
        static_cast<const T*>(bias), has_bias, m, n, k, alpha, beta);
    return check_kernel_launch();
}

template <typename T>
KestrelStatus launch_gemm_quantized_typed(const WeightDesc& weight,
                                         const void* a,
                                         void* c,
                                         const void* bias,
                                         int has_bias,
                                         uint64_t m,
                                         uint64_t n,
                                         uint64_t k,
                                         float alpha,
                                         float beta,
                                         cudaStream_t stream) {
    if (m == 1) {
        const bool grouped = weight.kind == KESTREL_QUANT_NVFP4 && sizeof(T) == 2 &&
            (reinterpret_cast<uintptr_t>(a) % (4 * sizeof(T))) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.qdata) % alignof(uint2)) == 0;
        const uint64_t needed = (n + kGemvWarps - 1) / kGemvWarps;
        const unsigned blocks = static_cast<unsigned>(
            needed > 65535u ? 65535u : needed);
        if (grouped) {
            gemm_quant_gemv_kernel<T, true><<<blocks, kGemvThreads, 0, stream>>>(
                static_cast<const T*>(a), weight, static_cast<T*>(c),
                static_cast<const T*>(bias), has_bias, n, k, alpha, beta, 0);
            return check_kernel_launch();
        }
        const int use_shared = k <= kMaxSharedCols ? 1 : 0;
        const size_t shared_bytes =
            use_shared != 0 ? static_cast<size_t>(k) * sizeof(float) : 0;
        gemm_quant_gemv_kernel<T><<<blocks, kGemvThreads, shared_bytes,
                                     stream>>>(
            static_cast<const T*>(a), weight, static_cast<T*>(c),
            static_cast<const T*>(bias), has_bias, n, k, alpha, beta,
            use_shared);
        return check_kernel_launch();
    }
    switch (choose_gemm_quant_tile(m, n, k)) {
        case kGemmTile16x64:
            return launch_gemm_quant_tile<T, 16, 64, 4, 2, 128>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile32x64:
            return launch_gemm_quant_tile<T, 32, 64, 4, 4, 128>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile64x64:
            return launch_gemm_quant_tile<T, 64, 64, 4, 4, 256>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile64x128:
            return launch_gemm_quant_tile<T, 64, 128, 8, 4, 256>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile128x64:
            return launch_gemm_quant_tile<T, 128, 64, 8, 4, 256>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile128x128:
            return launch_gemm_quant_tile<T, 128, 128, 8, 4, 512>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
    }
    return KESTREL_ERR_UNSUPPORTED;
}

template <typename T>
__global__ void embedding_lookup_quant_kernel(
    const uint32_t* __restrict__ token_ids,
    WeightDesc weight,
    T* __restrict__ out,
    uint64_t tokens,
    uint64_t hidden) {
    const size_t total = static_cast<size_t>(tokens * hidden);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t row = static_cast<uint64_t>(index) / hidden;
        const uint64_t col = static_cast<uint64_t>(index) % hidden;
        const uint32_t token = token_ids[row];
        store_float(out + index, weight_at(weight, token, col, hidden));
    }
}

}  // namespace

KestrelStatus launch_gemm_quantized(const WeightDesc& weight,
                                   const void* a,
                                   void* c,
                                   const void* bias,
                                   int has_bias,
                                   uint32_t dtype,
                                   uint64_t m,
                                   uint64_t n,
                                   uint64_t k,
                                   float alpha,
                                   float beta,
                                   cudaStream_t stream) {
    if (m == 0 || n == 0) {
        return KESTREL_OK;
    }
    uint32_t native_elements = 0;
    const bool native = native_quant_block_info(weight.kind, &native_elements,
                                                nullptr);
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED && (k % 32) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (native && (k % native_elements) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (weight.kind == KESTREL_QUANT_NVFP4) {
        if ((k % 16) != 0 || weight.qdata == nullptr ||
            weight.scales == nullptr ||
            !std::isfinite(weight.global_scale) ||
            weight.global_scale <= 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!native && weight.kind != KESTREL_QUANT_NONE &&
        weight.kind != KESTREL_QUANT_BLOCK_SCALED &&
        weight.kind != KESTREL_QUANT_PER_CHANNEL &&
        weight.kind != KESTREL_QUANT_NVFP4) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gemm_quantized_typed<float>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case KESTREL_DTYPE_F16:
            return launch_gemm_quantized_typed<__half>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case KESTREL_DTYPE_BF16:
            if constexpr (nvfp4_mma_build()) {
                if (weight.kind == KESTREL_QUANT_NVFP4 && m >= 2 &&
                    m <= 65535u * 16u && n % 16 == 0 && n / 16 <= 0x7fffffffu &&
                    k >= 512 && k % 64 == 0 && !has_bias && alpha == 1.0f &&
                    beta == 0.0f && reinterpret_cast<uintptr_t>(a) % alignof(uint4) == 0 &&
                    reinterpret_cast<uintptr_t>(weight.qdata) % alignof(uint2) == 0) {
                    // Wide tiles halve weight decoding, but a short K or a narrow
                    // output grid cannot amortize the extra registers and reduction.
                    const bool wide = m % 32 == 0 && n >= 4096 && k >= 4096;
                    const unsigned rows = wide ? 32 : 16;
                    const dim3 grid(static_cast<unsigned>(n / 16),
                                    static_cast<unsigned>((m + rows - 1) / rows));
                    const auto* input = static_cast<const __nv_bfloat16*>(a);
                    auto* output = static_cast<__nv_bfloat16*>(c);
                    if (m <= 8) {
                        nvfp4_mma<1><<<grid, 256, 0, stream>>>(input, weight, output, m, n, k);
                    } else if (wide) {
                        nvfp4_mma<4><<<grid, 256, 0, stream>>>(input, weight, output, m, n, k);
                    } else {
                        nvfp4_mma<2><<<grid, 256, 0, stream>>>(input, weight, output, m, n, k);
                    }
                    return check_kernel_launch();
                }
            }
            return launch_gemm_quantized_typed<__nv_bfloat16>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_embedding_lookup_quantized(const WeightDesc& weight,
                                               const uint32_t* token_ids,
                                               void* out,
                                               uint32_t out_dtype,
                                               uint64_t tokens,
                                               uint64_t hidden,
                                               cudaStream_t stream) {
    if (tokens == 0 || hidden == 0) {
        return KESTREL_OK;
    }
    uint32_t native_elements = 0;
    const bool native = native_quant_block_info(weight.kind, &native_elements,
                                                nullptr);
    if (native && (hidden % native_elements) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (weight.kind == KESTREL_QUANT_NVFP4) {
        if ((hidden % 16) != 0 || weight.qdata == nullptr ||
            weight.scales == nullptr ||
            !std::isfinite(weight.global_scale) ||
            weight.global_scale <= 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!native && weight.kind != KESTREL_QUANT_NONE &&
        weight.kind != KESTREL_QUANT_BLOCK_SCALED &&
        weight.kind != KESTREL_QUANT_PER_CHANNEL &&
        weight.kind != KESTREL_QUANT_NVFP4) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const size_t total = static_cast<size_t>(tokens * hidden);
    const unsigned blocks = grid_stride_blocks(total);
    switch (out_dtype) {
        case KESTREL_DTYPE_F32:
            embedding_lookup_quant_kernel<float><<<blocks, 256, 0, stream>>>(
                token_ids, weight, static_cast<float*>(out), tokens, hidden);
            break;
        case KESTREL_DTYPE_F16:
            embedding_lookup_quant_kernel<__half><<<blocks, 256, 0, stream>>>(
                token_ids, weight, static_cast<__half*>(out), tokens, hidden);
            break;
        case KESTREL_DTYPE_BF16:
            embedding_lookup_quant_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(token_ids, weight,
                                             static_cast<__nv_bfloat16*>(out),
                                             tokens, hidden);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia
