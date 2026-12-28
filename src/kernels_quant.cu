#include "kernels.h"
#include "kernels_quant.h"

#include "kernels_common.cuh"
#include "kernels_fp4.h"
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

/* Programmatic dependent launch (PDL) is only compiled when every target in
 * this build is SM90 or newer and the toolkit exposes launch attributes. */
constexpr bool pdl_available_build() {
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

struct PdlLaunchSpan {
    uintptr_t a0 = 0, a1 = 0;
    uintptr_t c0 = 0, c1 = 0;
    uintptr_t q0 = 0, q1 = 0;
    uintptr_t s0 = 0, s1 = 0;
};

struct PdlCaptureState {
    unsigned long long capture_id = 0;
    cudaStream_t stream = nullptr;
    bool valid = false;
    PdlLaunchSpan span{};
};

static thread_local PdlCaptureState g_pdl_capture;

static inline bool pdl_span_overlap(uintptr_t a0, uintptr_t a1, uintptr_t b0,
                                    uintptr_t b1) {
    return a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1;
}

/* Decides whether the upcoming small-M bf16 weight-only kernel may overlap
 * the previous tracked kernel in the same stream. Overlap is allowed in both
 * eager streams and CUDA graph capture only when the two weight-only GEMMs
 * touch disjoint output buffers and do not overwrite each other's
 * input/weight reads. A non-triggering primary kernel in between simply makes
 * the next PDL launch wait for its normal completion. */
static bool pdl_should_overlap(cudaStream_t stream, uint64_t m, uint64_t n,
                               uint64_t k, const void* a, const void* c,
                               const void* qdata, const void* scales) {
    if constexpr (!pdl_available_build()) {
        return false;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long capture_id = 0;
    if (cudaStreamGetCaptureInfo(stream, &status, &capture_id) != cudaSuccess) {
        (void)cudaGetLastError();
        status = cudaStreamCaptureStatusNone;
        capture_id = 0;
    }
    const unsigned long long track_id =
        (status == cudaStreamCaptureStatusActive) ? capture_id : 0ull;
    if (!g_pdl_capture.valid || g_pdl_capture.capture_id != track_id ||
        g_pdl_capture.stream != stream) {
        g_pdl_capture.valid = false;
        g_pdl_capture.capture_id = track_id;
        g_pdl_capture.stream = stream;
    }
    PdlLaunchSpan cur{};
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a);
    const uintptr_t cb = reinterpret_cast<uintptr_t>(c);
    cur.a0 = ab;
    cur.a1 = ab + static_cast<uintptr_t>(m) * static_cast<uintptr_t>(k) * 2u;
    cur.c0 = cb;
    cur.c1 = cb + static_cast<uintptr_t>(m) * static_cast<uintptr_t>(n) * 2u;
    if (qdata != nullptr) {
        const uintptr_t qb = reinterpret_cast<uintptr_t>(qdata);
        cur.q0 = qb;
        cur.q1 = qb + static_cast<uintptr_t>(n) * static_cast<uintptr_t>(k / 2u);
    }
    if (scales != nullptr) {
        const uintptr_t sb = reinterpret_cast<uintptr_t>(scales);
        cur.s0 = sb;
        cur.s1 = sb + static_cast<uintptr_t>(n) * static_cast<uintptr_t>(k / 16u);
    }
    bool use = false;
    if (g_pdl_capture.valid) {
        const PdlLaunchSpan& prev = g_pdl_capture.span;
        const bool conflict =
            pdl_span_overlap(cur.c0, cur.c1, prev.c0, prev.c1) ||
            pdl_span_overlap(cur.c0, cur.c1, prev.a0, prev.a1) ||
            pdl_span_overlap(cur.c0, cur.c1, prev.q0, prev.q1) ||
            pdl_span_overlap(cur.c0, cur.c1, prev.s0, prev.s1) ||
            pdl_span_overlap(prev.c0, prev.c1, cur.a0, cur.a1) ||
            pdl_span_overlap(prev.c0, prev.c1, cur.q0, cur.q1) ||
            pdl_span_overlap(prev.c0, prev.c1, cur.s0, cur.s1);
        use = !conflict;
    }
    g_pdl_capture.span = cur;
    g_pdl_capture.valid = true;
    return use;
}

template <typename KernelT, typename... Args>
static inline cudaError_t pdl_launch_kernel(bool use_pdl, dim3 grid,
                                            dim3 block, size_t smem,
                                            cudaStream_t stream,
                                            KernelT kernel, Args... args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (pdl_available_build()) {
        if (use_pdl) {
            cudaLaunchConfig_t config{};
            config.gridDim = grid;
            config.blockDim = block;
            config.dynamicSmemBytes = smem;
            config.stream = stream;
            cudaLaunchAttribute attribute{};
            attribute.id =
                cudaLaunchAttributeProgrammaticStreamSerialization;
            attribute.val.programmaticStreamSerializationAllowed = 1;
            config.attrs = &attribute;
            config.numAttrs = 1;
            return cudaLaunchKernelEx(&config, kernel, args...);
        }
    }
#endif
    kernel<<<grid, block, smem, stream>>>(args...);
    return cudaSuccess;
}

static inline KestrelStatus pdl_launch_status(cudaError_t error) {
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    return check_kernel_launch();
}

/* Exact signed 4-bit two's-complement nibble to float using the IEEE-754
 * mantissa trick: 8388608.0f + u holds u exactly in the low mantissa bits, so
 * (0x4B000000 | u) - 8388616.0f evaluates to (u - 8) with two ALU ops and no
 * shared-memory lookup or int-to-float conversion. */
__device__ __forceinline__ float int4_arith_to_f32(uint32_t nibble) {
    const uint32_t u = (nibble ^ 8u) & 0x0Fu;
    return __uint_as_float(0x4B000000u | u) - 8388616.0f;
}

/* Same reduction order as dot_int4_group32_lut, with arithmetic decoding so
 * the hot loop has no shared-memory lookup-table dependency. */
__device__ __forceinline__ float dot_int4_group32_arith(const uint4& packed,
                                                        const float xs[32]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float sums[4] = {};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t word = words[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t byte = (word >> (bi * 8)) & 0xFFu;
            const int j = wi * 8 + bi * 2;
            sums[bi] = fmaf(int4_arith_to_f32(byte & 0x0Fu), xs[j], sums[bi]);
            sums[bi] = fmaf(int4_arith_to_f32(byte >> 4), xs[j + 1], sums[bi]);
        }
    }
    return (sums[0] + sums[2]) + (sums[1] + sums[3]);
}

template <typename T>
__device__ __forceinline__ void store_gemv_epilogue(
    T* __restrict__ c, uint64_t row, float sum, const T* __restrict__ bias,
    int has_bias, float alpha, float beta, int epilogue, float divisor) {
    double value = static_cast<double>(alpha) * static_cast<double>(sum);
    if (beta != 0.0f) {
        value += static_cast<double>(beta) *
                 static_cast<double>(to_float(c[row]));
    }
    if (has_bias != 0) {
        value += static_cast<double>(to_float(bias[row]));
    }
    float result = static_cast<float>(value);
    if (epilogue == 1) {
        result = silu_f32(static_cast<float>(
            static_cast<double>(result) / static_cast<double>(divisor)));
    } else if (epilogue == 2) {
        result = sigmoid_f32(result);
    } else if (epilogue == 3) {
        result = 2.0f * sigmoid_f32(static_cast<float>(
            static_cast<double>(result) / static_cast<double>(divisor)));
    }
    store_float(c + row, result);
}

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
                                       int use_shared,
                                       int epilogue,
                                       float divisor) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ float int4_lut[16];
    float* shared_x = reinterpret_cast<float*>(smem_raw);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    if (use_shared != 0) {
        for (uint64_t col = tid; col < k; col += blockDim.x) {
            shared_x[col + ((col >> 5) << 2)] = to_float(a[col]);
        }
    }
    __syncthreads();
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
            const bool w_aligned =
                (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
            const bool x_aligned =
                (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
            for (uint64_t group = lane; group < groups; group += 32) {
                const uint64_t col = group << 5;
                const uint4 packed =
                    load_uint4_safe(row_bytes + (group << 4), w_aligned);
                const float scale = f16_bits_to_f32(row_scales[group]);
                float xs[32];
                if (use_shared != 0) {
                    const uint64_t sidx = col + ((col >> 5) << 2);
                    load_x16_values(shared_x + sidx, true, xs);
                    load_x16_values(shared_x + sidx + 16, true, xs + 16);
                } else {
                    load_x16_values(a + col, x_aligned, xs);
                    load_x16_values(a + col + 16, x_aligned, xs + 16);
                }
                sum += dot_int4_group32_lut(packed, xs, int4_lut) * scale;
            }
        } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
            const int8_t* row_data =
                reinterpret_cast<const int8_t*>(weight.qdata) + row * k;
            const bool w_aligned =
                (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
            const bool x_aligned =
                (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
            const uint64_t chunks = k >> 4;
            float parts[4] = {};
            for (uint64_t chunk = lane; chunk < chunks; chunk += 32) {
                const uint64_t col = chunk << 4;
                float wf[16];
                float xf[16];
                unpack_int8_16(row_data + col, w_aligned, wf);
                if (use_shared != 0) {
                    load_x16_values(shared_x + col + ((col >> 5) << 2), true, xf);
                } else {
                    load_x16_values(a + col, x_aligned, xf);
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    parts[i & 3] = fmaf(wf[i], xf[i], parts[i & 3]);
                }
            }
            sum = (parts[0] + parts[2]) + (parts[1] + parts[3]);
            for (uint64_t col = (chunks << 4) + lane; col < k; col += 32) {
                const float xv =
                    use_shared != 0 ? shared_x[col + ((col >> 5) << 2)]
                                    : to_float(a[col]);
                sum = fmaf(static_cast<float>(row_data[col]), xv, sum);
            }
            if (k > 0) {
                sum *= f16_bits_to_f32(weight.scales[row]);
            }
        } else if (native_device_is_weight_codec(weight.kind)) {
            for (uint64_t col = lane; col < k; col += 32) {
                const float xv =
                    use_shared != 0 ? shared_x[col + ((col >> 5) << 2)]
                                    : to_float(a[col]);
                sum = fmaf(native_weight_at(weight, row, col, k), xv, sum);
            }
        } else {
            const float* row_values = weight.values + row * k;
            for (uint64_t col = lane; col < k; col += 32) {
                const float xv =
                    use_shared != 0 ? shared_x[col + ((col >> 5) << 2)]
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
            float result = static_cast<float>(value);
            if (epilogue == 1) {
                result = silu_f32(static_cast<float>(
                    static_cast<double>(result) / static_cast<double>(divisor)));
            } else if (epilogue == 2) {
                result = sigmoid_f32(result);
            } else if (epilogue == 3) {
                result = 2.0f * sigmoid_f32(static_cast<float>(
                    static_cast<double>(result) / static_cast<double>(divisor)));
            }
            store_float(c + row, result);
        }
    }
}

/* Optimized canonical W4 block-scaled decode GEMV. Each warp processes
 * `kRowsPerWarp` output rows per group pass so activation values loaded into
 * registers are reused across those rows; arithmetic nibble decoding avoids
 * the shared lookup table. No shared activation staging is required, so the
 * kernel keeps full occupancy and can launch a block per row chunk. */
template <typename T, int kRowsPerWarp>
__global__ void gemm_quant_gemv_block_scaled_chunk_kernel(
    const T* __restrict__ a, WeightDesc weight, T* __restrict__ c,
    const T* __restrict__ bias, int has_bias, uint64_t n, uint64_t k,
    float alpha, float beta, int epilogue, float divisor) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool x_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    const uint64_t warp_row =
        (static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp) *
        kRowsPerWarp;
    const uint64_t row_stride = static_cast<uint64_t>(gridDim.x) *
                                kGemvWarps * kRowsPerWarp;
    for (uint64_t row0 = warp_row; row0 < n; row0 += row_stride) {
        float acc[kRowsPerWarp] = {};
        for (uint64_t group = lane; group < groups; group += 32) {
            uint4 packed[kRowsPerWarp];
            float scale[kRowsPerWarp];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const uint64_t row = row0 + static_cast<uint64_t>(r);
                if (row < n) {
                    const uint8_t* row_data = weight.qdata + row * row_bytes;
                    packed[r] = load_uint4_safe(
                        row_data + (group << 4), w_aligned);
                    scale[r] = f16_bits_to_f32(
                        weight.scales[row * groups + group]);
                } else {
                    packed[r] = make_uint4(0u, 0u, 0u, 0u);
                    scale[r] = 0.0f;
                }
            }
            float xs[32];
            const uint64_t col = group << 5;
            load_x16_values(a + col, x_aligned, xs);
            load_x16_values(a + col + 16, x_aligned, xs + 16);
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const uint64_t row = row0 + static_cast<uint64_t>(r);
                if (row < n) {
                    acc[r] += dot_int4_group32_arith(packed[r], xs) * scale[r];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const uint64_t row = row0 + static_cast<uint64_t>(r);
            if (row < n) {
                const float sum = warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    store_gemv_epilogue<T>(c, row, sum, bias, has_bias, alpha,
                                           beta, epilogue, divisor);
                }
            }
        }
    }
}

/* One block per output row with threads cooperatively covering K groups.
 * Used for very small N where warp-per-row would launch too few blocks or
 * leave most lanes idle; keeps the reduction deterministic. */
template <typename T>
__global__ void gemm_quant_gemv_block_scaled_rowsplit_kernel(
    const T* __restrict__ a, WeightDesc weight, T* __restrict__ c,
    const T* __restrict__ bias, int has_bias, uint64_t n, uint64_t k,
    float alpha, float beta, int epilogue, float divisor) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ float reduce_f[32];
    float* shared_x = reinterpret_cast<float*>(smem_raw);
    const unsigned tid = threadIdx.x;
    for (uint64_t col = tid; col < k; col += blockDim.x) {
        shared_x[col + ((col >> 5) << 2)] = to_float(a[col]);
    }
    __syncthreads();
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x); row < n;
         row += static_cast<uint64_t>(gridDim.x)) {
        const uint8_t* row_data = weight.qdata + row * row_bytes;
        const uint16_t* row_scales = weight.scales + row * groups;
        float local = 0.0f;
        for (uint64_t group = tid; group < groups;
             group += static_cast<uint64_t>(blockDim.x)) {
            const uint4 packed =
                load_uint4_safe(row_data + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            float xs[32];
            const uint64_t sidx = group * 36u;
            load_x16_values(shared_x + sidx, true, xs);
            load_x16_values(shared_x + sidx + 16, true, xs + 16);
            local += dot_int4_group32_arith(packed, xs) * scale;
        }
        const float sum =
            block_reduce_sum_f32(local, tid, blockDim.x, reduce_f);
        if (tid == 0) {
            store_gemv_epilogue<T>(c, row, sum, bias, has_bias, alpha, beta,
                                   epilogue, divisor);
        }
        __syncthreads();
    }
}

/* Small-batch weight-stationary quantized GEMV. One warp owns one output
 * row and reuses each decoded W4 scale group across up to `kBatchRows`
 * tokens, returning all token rows to the caller in one kernel launch. */
template <typename T, int kBatchRows>
__global__ void gemm_quant_gemv_batch_kernel(const T* __restrict__ a,
                                             WeightDesc weight,
                                             T* __restrict__ c, uint64_t m,
                                             uint64_t n, uint64_t k) {
    __shared__ float int4_lut[16];
    const unsigned tid = threadIdx.x;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    __syncthreads();
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool x_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    for (uint64_t row =
             static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp;
         row < n;
         row += static_cast<uint64_t>(gridDim.x) * kGemvWarps) {
        const uint8_t* row_data = weight.qdata + row * row_bytes;
        const uint16_t* row_scales = weight.scales + row * groups;
        float acc0[kBatchRows] = {};
        float acc1[kBatchRows] = {};
        for (uint64_t group = lane; group < groups; group += 32) {
            const uint4 packed = load_uint4_safe(
                row_data + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            const uint32_t words[4] = {packed.x, packed.y, packed.z,
                                       packed.w};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float q[16];
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int word_index = half * 2 + (p >> 2);
                    const uint32_t byte =
                        (words[word_index] >> ((p & 3) * 8)) & 0xFFu;
                    q[p * 2] = int4_lut[byte & 0x0Fu] * scale;
                    q[p * 2 + 1] = int4_lut[byte >> 4] * scale;
                }
                const uint64_t col = (group << 5) + half * 16;
#pragma unroll
                for (int t = 0; t < kBatchRows; ++t) {
                    if (static_cast<uint64_t>(t) >= m) {
                        break;
                    }
                    float xs[16];
                    load_x16_values(a + static_cast<uint64_t>(t) * k + col,
                                    x_aligned, xs);
#pragma unroll
                    for (int i = 0; i < 16; i += 2) {
                        acc0[t] = fmaf(q[i], xs[i], acc0[t]);
                        acc1[t] = fmaf(q[i + 1], xs[i + 1], acc1[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kBatchRows; ++t) {
            if (static_cast<uint64_t>(t) >= m) {
                break;
            }
            const float sum = warp_reduce_sum(acc0[t] + acc1[t]);
            if (lane == 0) {
                store_float(c + static_cast<uint64_t>(t) * n + row, sum);
            }
        }
    }
}

/* Narrow-K GEMV: several output rows share one warp so small reductions keep
 * all lanes busy (Width lanes cooperatively reduce one row). */
template <typename T, int Width>
__global__ void gemm_quant_gemv_narrow_kernel(const T* __restrict__ a,
                                              WeightDesc weight,
                                              T* __restrict__ c,
                                              const T* __restrict__ bias,
                                              int has_bias, uint64_t n,
                                              uint64_t k, float alpha,
                                              float beta, int use_shared,
                                              int epilogue, float divisor) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* shared_x = reinterpret_cast<float*>(smem_raw);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (use_shared != 0) {
        for (uint64_t col = tid; col < k; col += blockDim.x) {
            shared_x[col + ((col >> 5) << 2)] = to_float(a[col]);
        }
    }
    __syncthreads();
    constexpr unsigned kRowsPerWarp = 32u / Width;
    const unsigned sub_row = lane / Width;
    const unsigned lane_in_row = lane % Width;
    const uint64_t row_base =
        (static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp) *
            kRowsPerWarp +
        sub_row;
    const bool valid = row_base < n;
    const uint64_t row = valid ? row_base : 0;
    const bool x_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float sum = 0.0f;
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = k >> 5;
        const uint8_t* row_bytes = weight.qdata + row * (k >> 1);
        const uint16_t* row_scales = weight.scales + row * groups;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
        for (uint64_t group = lane_in_row; group < groups; group += Width) {
            const uint4 packed =
                load_uint4_safe(row_bytes + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            const uint64_t col = group << 5;
            float xs[32];
            if (use_shared != 0) {
                const uint64_t sidx = col + ((col >> 5) << 2);
                load_x16_values(shared_x + sidx, true, xs);
                load_x16_values(shared_x + sidx + 16, true, xs + 16);
            } else {
                load_x16_values(a + col, x_aligned, xs);
                load_x16_values(a + col + 16, x_aligned, xs + 16);
            }
            sum += dot_int4_group32_arith(packed, xs) * scale;
        }
    } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + row * k;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
        const uint64_t chunks = k >> 4;
        for (uint64_t chunk = lane_in_row; chunk < chunks; chunk += Width) {
            const uint64_t col = chunk << 4;
            float wf[16];
            float xf[16];
            unpack_int8_16(row_data + col, w_aligned, wf);
            if (use_shared != 0) {
                load_x16_values(shared_x + col + ((col >> 5) << 2), true, xf);
            } else {
                load_x16_values(a + col, x_aligned, xf);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sum = fmaf(wf[i], xf[i], sum);
            }
        }
        if (k > 0) {
            sum *= f16_bits_to_f32(weight.scales[row]);
        }
    }
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset, Width);
    }
    if (valid && lane_in_row == 0) {
        double value = static_cast<double>(alpha) * static_cast<double>(sum);
        if (beta != 0.0f) {
            value += static_cast<double>(beta) *
                     static_cast<double>(to_float(c[row]));
        }
        if (has_bias != 0) {
            value += static_cast<double>(to_float(bias[row]));
        }
        float result = static_cast<float>(value);
        if (epilogue == 1) {
            result = silu_f32(static_cast<float>(
                static_cast<double>(result) / static_cast<double>(divisor)));
        } else if (epilogue == 2) {
            result = sigmoid_f32(result);
        } else if (epilogue == 3) {
            result = 2.0f * sigmoid_f32(static_cast<float>(
                static_cast<double>(result) / static_cast<double>(divisor)));
        }
        store_float(c + row, result);
    }
}

/* W4A8-INT8 prefill GEMM for canonical block-scaled W4 weights (BF16 input
 * and output). Each group of 32 activation values is quantized to symmetric
 * INT8 with a per-group scale and each INT4 weight group is decoded to INT8
 * (exact integer codes); the f16 weight scale and activation scale are applied
 * in FP32 after the INT8 tensor-core MMA. Eight producer warps convert/decode
 * the next 64-column K stage into a double-buffered shared tile while eight
 * consumer warps run the previous stage's MMA. Block tile 128x128. */
__device__ __forceinline__ uint32_t pack_int8_pair(float x0, float x1) {
    int v0 = __float2int_rn(x0);
    int v1 = __float2int_rn(x1);
    v0 = v0 < -127 ? -127 : (v0 > 127 ? 127 : v0);
    v1 = v1 < -127 ? -127 : (v1 > 127 ? 127 : v1);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v0))) |
           (static_cast<uint32_t>(
                static_cast<uint8_t>(static_cast<int8_t>(v1)))
            << 8);
}

__device__ __forceinline__ uint32_t nibble_pair_arith(uint32_t b) {
    const uint32_t lo = (((b & 15u) ^ 8u) + 0xF8u) & 0xFFu;
    const uint32_t hi = ((((b >> 4) & 15u) ^ 8u) + 0xF8u) & 0xFFu;
    return lo | (hi << 8);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mma_int8_m16n8k32(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    d[0] = 0;
    d[1] = 0;
    d[2] = 0;
    d[3] = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__global__ __launch_bounds__(512, 1) void gemm_quant_w4_int8_pipe_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc weight,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k,
    int m_tiles, int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int Stride = BK + 16;
    constexpr int GROUPS = 2;
    __shared__ __align__(16) uint8_t s_a_storage[2][BM][Stride];
    __shared__ __align__(16) uint8_t s_w_storage[2][BN][Stride];
    __shared__ float s_wscale_storage[2][GROUPS][BN];
    __shared__ float s_xscale_storage[2][BM][GROUPS];
    uint8_t* s_a = &s_a_storage[0][0][0];
    uint8_t* s_w = &s_w_storage[0][0][0];
    float* s_wscale = &s_wscale_storage[0][0][0];
    float* s_xscale = &s_xscale_storage[0][0][0];
    const unsigned tid = threadIdx.x;
    const int bid = (int)blockIdx.x;
    /* Visit all N tiles of one M tile consecutively so the active A row slab
     * stays hot in L2; weights also fit in L2 for dense projections. */
    const int n_tile = (n_tiles > 0) ? (bid % n_tiles) : 0;
    const int m_tile = (n_tiles > 0) ? (bid / n_tiles) : 0;
    const uint64_t m0 = (uint64_t)m_tile * BM;
    const uint64_t n0 = (uint64_t)n_tile * BN;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const uint32_t num_stages = (uint32_t)(groups / GROUPS);
    const bool producer = tid < 256u;
    const unsigned lane = tid & 31u;
    const uint8_t* qdata = weight.qdata;
    const uint16_t* scales = weight.scales;

    auto load_stage = [&](uint32_t stage, int buf) {
        const uint64_t k0 = (uint64_t)stage * BK;
        const uint32_t g = stage * GROUPS;
        uint8_t* sa = s_a + (size_t)buf * BM * Stride;
        uint8_t* sw = s_w + (size_t)buf * BN * Stride;
        float* swsc = s_wscale + (size_t)buf * GROUPS * BN;
        float* sx = s_xscale + (size_t)buf * BM * GROUPS;
        const unsigned row = tid >> 1;
        const unsigned seg = tid & 1u;
        const uint64_t gm = m0 + row;
#pragma unroll
        for (int gi = 0; gi < GROUPS; ++gi) {
            alignas(16) __nv_bfloat16 raw[16];
            if (gm < m) {
                const __nv_bfloat16* src = a + gm * k + k0 + gi * 32 + seg * 16;
                uint4 v0 = *reinterpret_cast<const uint4*>(src);
                uint4 v1 = *reinterpret_cast<const uint4*>(src + 8);
                memcpy(raw, &v0, 16);
                memcpy(raw + 8, &v1, 16);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) raw[i] = __float2bfloat16_rn(0.0f);
            }
            float xf[16];
            float maxabs = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                xf[i] = __bfloat162float(raw[i]);
                maxabs = fmaxf(maxabs, fabsf(xf[i]));
            }
            maxabs = fmaxf(maxabs, __shfl_xor_sync(0xFFFFFFFFu, maxabs, 1));
            const float scale = maxabs * (1.0f / 127.0f);
            const float inv = maxabs > 0.0f ? __fdividef(127.0f, maxabs) : 0.0f;
            uint32_t w[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                w[q] = pack_int8_pair(xf[4 * q] * inv, xf[4 * q + 1] * inv) |
                       (pack_int8_pair(xf[4 * q + 2] * inv,
                                       xf[4 * q + 3] * inv) << 16);
            }
            *reinterpret_cast<uint4*>(sa + (size_t)row * Stride + gi * 32 + seg * 16) =
                make_uint4(w[0], w[1], w[2], w[3]);
            if (seg == 0) sx[(size_t)row * GROUPS + gi] = scale;
        }
        const uint64_t nr = n0 + row;
#pragma unroll
        for (int gi = 0; gi < GROUPS; ++gi) {
            uint2 wr = make_uint2(0u, 0u);
            if (nr < n) {
                const uint8_t* src = qdata + nr * row_bytes + (k0 >> 1) +
                                     gi * 16 + seg * 8;
                wr = *reinterpret_cast<const uint2*>(src);
            }
            const uint32_t w0 = wr.x;
            const uint32_t w1 = wr.y;
            uint32_t o0, o1, o2, o3;
            o0 = nibble_pair_arith(w0 & 0xFFu) | (nibble_pair_arith((w0 >> 8) & 0xFFu) << 16);
            o1 = nibble_pair_arith((w0 >> 16) & 0xFFu) | (nibble_pair_arith(w0 >> 24) << 16);
            o2 = nibble_pair_arith(w1 & 0xFFu) | (nibble_pair_arith((w1 >> 8) & 0xFFu) << 16);
            o3 = nibble_pair_arith((w1 >> 16) & 0xFFu) | (nibble_pair_arith(w1 >> 24) << 16);
            *reinterpret_cast<uint4*>(sw + (size_t)row * Stride + gi * 32 + seg * 16) =
                make_uint4(o0, o1, o2, o3);
        }
        swsc[seg * BN + row] =
            nr < n ? f16_bits_to_f32(scales[nr * groups + g + seg]) : 0.0f;
    };

    auto cta_sync = []() { asm volatile("bar.sync 0;" ::: "memory"); };
    if (producer) {
        load_stage(0, 0);
        cta_sync();
        for (uint32_t stage = 0; stage < num_stages; ++stage) {
            if (stage + 1 < num_stages) {
                load_stage(stage + 1, (int)((stage + 1) & 1u));
            }
            cta_sync();
        }
    } else {
        cta_sync();
        float acc[2][8][4] = {};
        const unsigned ctid = tid - 256u;
        const unsigned warp = ctid >> 5;
        const unsigned group = lane >> 2;
        const unsigned pair = lane & 3u;
        const unsigned warp_m = warp >> 1;
        const unsigned warp_n = warp & 1u;
        const int cols_base = (int)warp_n * 64;
        for (uint32_t stage = 0; stage < num_stages; ++stage) {
            const int cur = (int)(stage & 1u);
            const uint8_t* sa = s_a + (size_t)cur * BM * Stride;
            const uint8_t* sw = s_w + (size_t)cur * BN * Stride;
            const float* swsc = s_wscale + (size_t)cur * GROUPS * BN;
            const float* sx = s_xscale + (size_t)cur * BM * GROUPS;
            const unsigned arow_base = warp_m * 32;
#pragma unroll
            for (int gi = 0; gi < GROUPS; ++gi) {
                const int koff = gi * 32;
                uint32_t af[2][4];
#pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    const unsigned r0 = arow_base + ms * 16 + group;
                    const unsigned r1 = r0 + 8;
                    af[ms][0] = *reinterpret_cast<const uint32_t*>(
                        sa + r0 * Stride + koff + pair * 4);
                    af[ms][1] = *reinterpret_cast<const uint32_t*>(
                        sa + r1 * Stride + koff + pair * 4);
                    af[ms][2] = *reinterpret_cast<const uint32_t*>(
                        sa + r0 * Stride + koff + pair * 4 + 16);
                    af[ms][3] = *reinterpret_cast<const uint32_t*>(
                        sa + r1 * Stride + koff + pair * 4 + 16);
                }
                const float x00 = sx[(arow_base + group) * GROUPS + gi];
                const float x01 = sx[(arow_base + group + 8) * GROUPS + gi];
                const float x10 = sx[(arow_base + 16 + group) * GROUPS + gi];
                const float x11 =
                    sx[(arow_base + 16 + group + 8) * GROUPS + gi];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = cols_base + nt * 8 + (int)group;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                        sw + col * Stride + koff + pair * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                        sw + col * Stride + koff + pair * 4 + 16);
                    const int ocol = cols_base + nt * 8 + 2 * (int)pair;
                    const float2 wsl =
                        *reinterpret_cast<const float2*>(&swsc[gi * BN + ocol]);
                    const float ws0 = wsl.x;
                    const float ws1 = wsl.y;
                    int32_t di[4];
                    mma_int8_m16n8k32(di, af[0][0], af[0][1], af[0][2],
                                      af[0][3], b0, b1);
                    acc[0][nt][0] = fmaf(__int2float_rn(di[0]), ws0 * x00, acc[0][nt][0]);
                    acc[0][nt][1] = fmaf(__int2float_rn(di[1]), ws1 * x00, acc[0][nt][1]);
                    acc[0][nt][2] = fmaf(__int2float_rn(di[2]), ws0 * x01, acc[0][nt][2]);
                    acc[0][nt][3] = fmaf(__int2float_rn(di[3]), ws1 * x01, acc[0][nt][3]);
                    mma_int8_m16n8k32(di, af[1][0], af[1][1], af[1][2],
                                      af[1][3], b0, b1);
                    acc[1][nt][0] = fmaf(__int2float_rn(di[0]), ws0 * x10, acc[1][nt][0]);
                    acc[1][nt][1] = fmaf(__int2float_rn(di[1]), ws1 * x10, acc[1][nt][1]);
                    acc[1][nt][2] = fmaf(__int2float_rn(di[2]), ws0 * x11, acc[1][nt][2]);
                    acc[1][nt][3] = fmaf(__int2float_rn(di[3]), ws1 * x11, acc[1][nt][3]);
                }
            }
            cta_sync();
        }
#pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const uint64_t r0 = m0 + warp_m * 32 + ms * 16 + group;
            const uint64_t r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint64_t c0 = n0 + cols_base + nt * 8 + 2 * pair;
                if (r0 < m) {
                    if (c0 < n) out[r0 * n + c0] = __float2bfloat16_rn(acc[ms][nt][0]);
                    if (c0 + 1 < n) out[r0 * n + c0 + 1] = __float2bfloat16_rn(acc[ms][nt][1]);
                }
                if (r1 < m) {
                    if (c0 < n) out[r1 * n + c0] = __float2bfloat16_rn(acc[ms][nt][2]);
                    if (c0 + 1 < n) out[r1 * n + c0 + 1] = __float2bfloat16_rn(acc[ms][nt][3]);
                }
            }
        }
    }
#endif
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t load_shared_f16x2(const __half* ptr) {
    return *reinterpret_cast<const uint32_t*>(ptr);
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


/* Small-batch W4A16 Tensor Core GEMM for canonical block-scaled W4 weights
 * (BF16 input and output, m in [2, 16]). One block covers a 16x128 output
 * tile with K stage 64 (two scale groups). All 256 threads decode/dequantize
 * the weight tile into FP16 and convert the BF16 activation rows into FP16 in
 * shared memory, then eight warps issue m16n8k16 MMA with FP32 accumulation.
 * m is padded to 16 rows; outputs outside m are not written. */
template <int BN>
__global__ __launch_bounds__(BN == 128 ? 256 : (BN == 64 ? 128 : 64), BN == 128 ? 2 : 4)
void gemm_quant_w4_mma_small_kernel(
    const __nv_bfloat16* __restrict__ a,
    WeightDesc weight,
    __nv_bfloat16* __restrict__ out,
    uint64_t m,
    uint64_t n,
    uint64_t k) {
#if __CUDA_ARCH__ >= 800
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int BStride = BK + 8;
    constexpr int kThreads = BN == 128 ? 256 : (BN == 64 ? 128 : 64);
    constexpr int kGroupsPerStage = BK / 32;
    constexpr int kWeightTasks = BN * kGroupsPerStage;
    constexpr int kATasks = BM * (BK / 8);
    __shared__ __align__(16) __half s_w[BN][BStride];
    __shared__ __align__(16) __half s_a[BM][BStride];
    const unsigned tid = threadIdx.x;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool a_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float acc[2][4] = {};
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;

    for (uint64_t k0 = 0; k0 < k; k0 += BK) {
        const uint64_t g0 = k0 >> 5;
        for (int task = static_cast<int>(tid); task < kWeightTasks;
             task += kThreads) {
            const uint64_t wrow = static_cast<unsigned>(task) / kGroupsPerStage;
            const unsigned gidx =
                static_cast<unsigned>(task) - wrow * kGroupsPerStage;
            const uint64_t nrow = n0 + wrow;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_w[wrow][gidx * 32]);
            if (nrow < n) {
                const uint8_t* src = weight.qdata + nrow * row_bytes +
                                     (k0 >> 1) + gidx * 16;
                uint4 p;
                if (w_aligned) {
                    p = *reinterpret_cast<const uint4*>(src);
                } else {
                    alignas(16) uint8_t tmp[16];
                    for (int i = 0; i < 16; ++i) tmp[i] = src[i];
                    memcpy(&p, tmp, 16);
                }
                const float scale = f16_bits_to_f32(
                    weight.scales[nrow * groups + g0 + gidx]);
                const uint32_t words[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t word = words[wi];
                    const uint32_t b0 = word & 0xFFu;
                    const uint32_t b1 = (word >> 8) & 0xFFu;
                    const uint32_t b2 = (word >> 16) & 0xFFu;
                    const uint32_t b3 = word >> 24;
                    dst[wi * 4 + 0] = pack_f16x2(
                        int4_arith_to_f32(b0 & 15u) * scale,
                        int4_arith_to_f32(b0 >> 4) * scale);
                    dst[wi * 4 + 1] = pack_f16x2(
                        int4_arith_to_f32(b1 & 15u) * scale,
                        int4_arith_to_f32(b1 >> 4) * scale);
                    dst[wi * 4 + 2] = pack_f16x2(
                        int4_arith_to_f32(b2 & 15u) * scale,
                        int4_arith_to_f32(b2 >> 4) * scale);
                    dst[wi * 4 + 3] = pack_f16x2(
                        int4_arith_to_f32(b3 & 15u) * scale,
                        int4_arith_to_f32(b3 >> 4) * scale);
                }
            } else {
#pragma unroll
                for (int p = 0; p < 16; ++p) dst[p] = 0u;
            }
        }
        for (int task = static_cast<int>(tid); task < kATasks;
             task += kThreads) {
            const unsigned row_local =
                static_cast<unsigned>(task) / (BK / 8);
            const unsigned seg =
                static_cast<unsigned>(task) - row_local * (BK / 8);
            const unsigned col = seg * 8u;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (row_local < m) {
                const __nv_bfloat16* src =
                    a + static_cast<uint64_t>(row_local) * k + k0 + col;
                uint4 raw;
                if (a_aligned) {
                    raw = *reinterpret_cast<const uint4*>(src);
                } else {
                    alignas(16) __nv_bfloat16 tmp[8];
                    for (int i = 0; i < 8; ++i) tmp[i] = src[i];
                    memcpy(&raw, tmp, 16);
                }
                alignas(16) __nv_bfloat16 vals[8];
                memcpy(vals, &raw, 16);
                uint32_t hwords[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hwords[j] = pack_f16x2(
                        __bfloat162float(vals[2 * j]),
                        __bfloat162float(vals[2 * j + 1]));
                }
                packed = make_uint4(hwords[0], hwords[1], hwords[2],
                                    hwords[3]);
            }
            *reinterpret_cast<uint4*>(&s_a[row_local][col]) = packed;
        }
        __syncthreads();
        const unsigned cols_base = warp * 16u;
#pragma unroll
        for (int ksub = 0; ksub < BK; ksub += 16) {
            const unsigned ac0 = ksub + 2 * pair;
            const unsigned ac1 = ac0 + 8;
            const uint32_t a0 = load_shared_f16x2(&s_a[group][ac0]);
            const uint32_t a1 = load_shared_f16x2(&s_a[group + 8][ac0]);
            const uint32_t a2 = load_shared_f16x2(&s_a[group][ac1]);
            const uint32_t a3 = load_shared_f16x2(&s_a[group + 8][ac1]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const unsigned wr = cols_base + nt * 8u + group;
                const uint32_t b0 = load_shared_f16x2(&s_w[wr][ac0]);
                const uint32_t b1 = load_shared_f16x2(&s_w[wr][ac1]);
                mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    const uint64_t row0 = group;
    const uint64_t row1 = group + 8;
    const uint64_t cols_base = n0 + warp * 16u;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const uint64_t col0 = cols_base + nt * 8u + 2 * pair;
        const uint64_t col1 = col0 + 1;
        if (row0 < m) {
            if (col0 < n) out[row0 * n + col0] = __float2bfloat16_rn(acc[nt][0]);
            if (col1 < n) out[row0 * n + col1] = __float2bfloat16_rn(acc[nt][1]);
        }
        if (row1 < m) {
            if (col0 < n) out[row1 * n + col0] = __float2bfloat16_rn(acc[nt][2]);
            if (col1 < n) out[row1 * n + col1] = __float2bfloat16_rn(acc[nt][3]);
        }
    }
#endif
}

/* Register-direct W4 group-32 small-batch GEMM using FP16 MMA (BF16 input and
 * output, m in [1, 16]). One block covers ChannelTiles*16 output rows for
 * Tiles*8 tokens; eight warps split K and decode packed nibbles straight into
 * the MMA A fragments from a shared 256-entry fp16 pair table, avoiding
 * shared-memory weight staging and per-stage barriers. Each lane loads 16 K
 * values per row pair, applies the group-32 f16 scale (identical rounding to
 * fp32 multiply followed by fp16 conversion), and feeds m16n8k16 MMA with the
 * activations converted to FP16 on the fly. Partial sums across the eight
 * K-split warps are reduced once through shared memory at the end. */
__device__ __forceinline__ uint32_t w4_half2_bits(__half2 value) {
    return *reinterpret_cast<const uint32_t*>(&value);
}

__device__ __forceinline__ __half2 w4_bits_to_half2(uint32_t bits) {
    return *reinterpret_cast<const __half2*>(&bits);
}

/* Signed two's-complement nibbles n map to u=(n^8)&15 with value u-8.
 * Precompute every byte's (n0-8, n1-8) pair as exact fp16 values; the table
 * lookup plus half2 scale multiply yields the same bits as the bit-spread
 * magic sequence while cutting the per-nibble decode ALU cost. */
__device__ __forceinline__ void w4_init_half2_lut(uint32_t* lut,
                                                  unsigned tid,
                                                  unsigned threads) {
    for (unsigned i = tid; i < 256u; i += threads) {
        const int n0 = static_cast<int>((i & 15u) ^ 8u) - 8;
        const int n1 = static_cast<int>(((i >> 4) & 15u) ^ 8u) - 8;
        const __half2 pair =
            __halves2half2(__int2half_rn(n0), __int2half_rn(n1));
        lut[i] = w4_half2_bits(pair);
    }
}

__device__ __forceinline__ void w4_decode_4nibbles_half2(
    uint32_t packed16, const uint32_t* lut, uint32_t scale_pair_bits,
    uint32_t* out_lo, uint32_t* out_hi) {
    /* Nibbles stay paired in k order (0,1) and (2,3) to match the MMA
     * B-fragment permutation. */
    const __half2 scale = w4_bits_to_half2(scale_pair_bits);
    const __half2 lo =
        __hmul2(w4_bits_to_half2(lut[packed16 & 0xFFu]), scale);
    const __half2 hi =
        __hmul2(w4_bits_to_half2(lut[packed16 >> 8]), scale);
    *out_lo = w4_half2_bits(lo);
    *out_hi = w4_half2_bits(hi);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_bits(uint32_t packed) {
    const float lo = __uint_as_float(packed << 16);
    const float hi = __uint_as_float(packed & 0xFFFF0000u);
    const __half2 halves = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&halves);
}

template <int Tiles, int ChannelTiles>
__global__ void gemm_quant_w4_mma_reg_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc weight,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
    kestrel_pdl_trigger();
    __shared__ uint32_t w4_lut[256];
    w4_init_half2_lut(w4_lut, threadIdx.x, blockDim.x);
    __syncthreads();
    const uint64_t base = static_cast<uint64_t>(blockIdx.y) * (8 * Tiles);
    const uint64_t row0 =
        static_cast<uint64_t>(blockIdx.x) * (16 * ChannelTiles);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const uint8_t* qdata = weight.qdata;
    const uint16_t* scales = weight.scales;
    float d[Tiles][ChannelTiles][4] = {};
    for (uint64_t col_base = static_cast<uint64_t>(warp) * 64u;
         col_base < k; col_base += 512u) {
        const uint64_t col = col_base + pair * 16u;
        const bool col_valid = col < k;
        const uint64_t col_safe = col_valid ? col : 0u;
        uint2 act[Tiles][4];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const uint64_t token = base + static_cast<uint64_t>(t) * 8u + group;
            const bool valid = token < m;
            const uint4* ptr = reinterpret_cast<const uint4*>(
                a + (valid ? token : 0u) * k + col_safe);
            const uint4 first = ptr[0];
            const uint4 last = ptr[1];
            const uint4 f0 = valid ? first : make_uint4(0u, 0u, 0u, 0u);
            const uint4 f1 = valid ? last : make_uint4(0u, 0u, 0u, 0u);
            act[t][0] = make_uint2(bf16x2_to_f16x2_bits(f0.x),
                                   bf16x2_to_f16x2_bits(f0.y));
            act[t][1] = make_uint2(bf16x2_to_f16x2_bits(f0.z),
                                   bf16x2_to_f16x2_bits(f0.w));
            act[t][2] = make_uint2(bf16x2_to_f16x2_bits(f1.x),
                                   bf16x2_to_f16x2_bits(f1.y));
            act[t][3] = make_uint2(bf16x2_to_f16x2_bits(f1.z),
                                   bf16x2_to_f16x2_bits(f1.w));
        }
        const uint64_t byte_off = col_safe >> 1;
        const uint64_t gidx = col_safe >> 5;
#pragma unroll
        for (int c = 0; c < ChannelTiles; ++c) {
            const uint64_t row = row0 + static_cast<uint64_t>(c) * 16u;
            uint2 q0 = make_uint2(0u, 0u);
            uint2 q1 = make_uint2(0u, 0u);
            uint32_t scale_pair0 = 0u;
            uint32_t scale_pair1 = 0u;
            if (col_valid && row < n) {
                const uint64_t r_lo = row + group;
                const uint64_t r_hi = r_lo + 8u;
                uint32_t b0 = 0u;
                uint32_t b1 = 0u;
                if (r_lo < n) {
                    q0 = *reinterpret_cast<const uint2*>(
                        qdata + r_lo * row_bytes + byte_off);
                    b0 = scales[r_lo * groups + gidx];
                }
                if (r_hi < n) {
                    q1 = *reinterpret_cast<const uint2*>(
                        qdata + r_hi * row_bytes + byte_off);
                    b1 = scales[r_hi * groups + gidx];
                }
                scale_pair0 = b0 | (b0 << 16);
                scale_pair1 = b1 | (b1 << 16);
            }
            const uint32_t q0w[2] = {q0.x, q0.y};
            const uint32_t q1w[2] = {q1.x, q1.y};
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                const uint32_t shift = static_cast<uint32_t>(slice & 1) * 16u;
                const uint32_t packed0 =
                    (q0w[slice >> 1] >> shift) & 0xFFFFu;
                const uint32_t packed1 =
                    (q1w[slice >> 1] >> shift) & 0xFFFFu;
                uint32_t a0, a1, a2, a3;
                w4_decode_4nibbles_half2(packed0, w4_lut, scale_pair0, &a0,
                                         &a2);
                w4_decode_4nibbles_half2(packed1, w4_lut, scale_pair1, &a1,
                                         &a3);
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    const uint2 x = act[t][slice];
                    mma_f16_m16n8k16(d[t][c], a0, a1, a2, a3, x.x, x.y);
                }
            }
        }
    }
    __shared__ float scratch[Tiles * ChannelTiles][8][4][32];
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int c = 0; c < ChannelTiles; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scratch[t * ChannelTiles + c][warp][j][lane] = d[t][c][j];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned f = warp; f < static_cast<unsigned>(Tiles * ChannelTiles * 4);
         f += 8u) {
        const unsigned j = f & 3u;
        const unsigned tc = f >> 2;
        const unsigned c = tc % ChannelTiles;
        const unsigned t = tc / ChannelTiles;
        const uint64_t token =
            base + static_cast<uint64_t>(t) * 8u + pair * 2u + (j & 1u);
        if (token < m) {
            const uint64_t row = row0 + static_cast<uint64_t>(c) * 16u;
            const uint64_t channel = row + group + (j >= 2u ? 8u : 0u);
            if (channel < n) {
                float sums[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sums[i] = scratch[tc][2 * i][j][lane] +
                              scratch[tc][2 * i + 1][j][lane];
                }
                const float sum =
                    (sums[0] + sums[1]) + (sums[2] + sums[3]);
                out[token * n + channel] = __float2bfloat16_rn(sum);
            }
        }
    }
#endif
}

/* Register-direct W8 per-channel small-batch GEMM using FP16 MMA (BF16
 * input/output, m in [1,16]). Weights are signed int8 bytes with one f16
 * scale per row; each lane loads 16 bytes per channel pair, converts two
 * bytes at a time to half2 with a magic-add trick (1024+u-128), multiplies
 * by the f16 row scale, and feeds m16n8k16 MMA. The FP16 weight rounding is
 * far below the BF16 output tolerance and avoids scalar shared staging. */
__device__ __forceinline__ uint32_t w8_pair_bytes_to_f16x2(
    uint32_t two_bytes, uint32_t scale_pair_bits) {
    const uint32_t spread = __byte_perm(two_bytes, 0u, 0x4140u);
    const uint32_t u = spread ^ 0x00800080u;
    __half2 value = __hsub2(w4_bits_to_half2(0x64006400u | u),
                            w4_bits_to_half2(0x64806480u));
    value = __hmul2(value, w4_bits_to_half2(scale_pair_bits));
    return w4_half2_bits(value);
}

__device__ __forceinline__ void w8_decode_4bytes_half2(
    uint32_t four_bytes, uint32_t scale_pair_bits, uint32_t* out_lo,
    uint32_t* out_hi) {
    *out_lo =
        w8_pair_bytes_to_f16x2(four_bytes & 0xFFFFu, scale_pair_bits);
    *out_hi =
        w8_pair_bytes_to_f16x2(four_bytes >> 16, scale_pair_bits);
}

template <int Tiles, int ChannelTiles, int Warps = 8, bool Accumulate = false>
__global__ void gemm_quant_w8_mma_reg_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc weight,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
    const uint64_t base = static_cast<uint64_t>(blockIdx.y) * (8 * Tiles);
    const uint64_t row0 =
        static_cast<uint64_t>(blockIdx.x) * (16 * ChannelTiles);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const uint8_t* qdata = weight.qdata;
    float d[Tiles][ChannelTiles][4] = {};
    for (uint64_t col_base = static_cast<uint64_t>(warp) * 64u;
         col_base < k; col_base += static_cast<uint64_t>(Warps) * 64u) {
        const uint64_t col = col_base + pair * 16u;
        const bool col_valid = col < k;
        const uint64_t col_safe = col_valid ? col : 0u;
        uint2 act[Tiles][4];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const uint64_t token = base + static_cast<uint64_t>(t) * 8u + group;
            const bool valid = token < m;
            const uint4* ptr = reinterpret_cast<const uint4*>(
                a + (valid ? token : 0u) * k + col_safe);
            const uint4 first = ptr[0];
            const uint4 last = ptr[1];
            const uint4 f0 = valid ? first : make_uint4(0u, 0u, 0u, 0u);
            const uint4 f1 = valid ? last : make_uint4(0u, 0u, 0u, 0u);
            act[t][0] = make_uint2(bf16x2_to_f16x2_bits(f0.x),
                                   bf16x2_to_f16x2_bits(f0.y));
            act[t][1] = make_uint2(bf16x2_to_f16x2_bits(f0.z),
                                   bf16x2_to_f16x2_bits(f0.w));
            act[t][2] = make_uint2(bf16x2_to_f16x2_bits(f1.x),
                                   bf16x2_to_f16x2_bits(f1.y));
            act[t][3] = make_uint2(bf16x2_to_f16x2_bits(f1.z),
                                   bf16x2_to_f16x2_bits(f1.w));
        }
#pragma unroll
        for (int c = 0; c < ChannelTiles; ++c) {
            const uint64_t row = row0 + static_cast<uint64_t>(c) * 16u;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t scale_pair0 = 0u;
            uint32_t scale_pair1 = 0u;
            if (col_valid && row < n) {
                const uint64_t r_lo = row + group;
                const uint64_t r_hi = r_lo + 8u;
                q0 = *reinterpret_cast<const uint4*>(
                    qdata + r_lo * k + col_safe);
                q1 = *reinterpret_cast<const uint4*>(
                    qdata + r_hi * k + col_safe);
                const uint32_t b0 = weight.scales[r_lo];
                const uint32_t b1 = weight.scales[r_hi];
                scale_pair0 = b0 | (b0 << 16);
                scale_pair1 = b1 | (b1 << 16);
            }
            const uint32_t q0w[4] = {q0.x, q0.y, q0.z, q0.w};
            const uint32_t q1w[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                uint32_t a0, a1, a2, a3;
                w8_decode_4bytes_half2(q0w[slice], scale_pair0, &a0, &a2);
                w8_decode_4bytes_half2(q1w[slice], scale_pair1, &a1, &a3);
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    const uint2 x = act[t][slice];
                    mma_f16_m16n8k16(d[t][c], a0, a1, a2, a3, x.x, x.y);
                }
            }
        }
    }
    __shared__ float scratch[Tiles * ChannelTiles][Warps][4][32];
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int c = 0; c < ChannelTiles; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scratch[t * ChannelTiles + c][warp][j][lane] = d[t][c][j];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned f = warp; f < static_cast<unsigned>(Tiles * ChannelTiles * 4);
         f += static_cast<unsigned>(Warps)) {
        const unsigned j = f & 3u;
        const unsigned tc = f >> 2;
        const unsigned c = tc % ChannelTiles;
        const unsigned t = tc / ChannelTiles;
        const uint64_t token =
            base + static_cast<uint64_t>(t) * 8u + pair * 2u + (j & 1u);
        if (token < m) {
            const uint64_t row = row0 + static_cast<uint64_t>(c) * 16u;
            const uint64_t channel = row + group + (j >= 2u ? 8u : 0u);
            if (channel < n) {
                float sum;
                if constexpr (Warps == 8) {
                    float sums[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sums[i] = scratch[tc][2 * i][j][lane] +
                                  scratch[tc][2 * i + 1][j][lane];
                    }
                    sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                } else {
                    sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < Warps; ++w) {
                        sum += scratch[tc][w][j][lane];
                    }
                }
                if constexpr (Accumulate) {
                    sum += to_float(out[token * n + channel]);
                }
                out[token * n + channel] = __float2bfloat16_rn(sum);
            }
        }
    }
#endif
}

/* Large-M W8 per-channel prefill GEMM (BF16 input/output).
 * Block tile 128x128, K stage 64; eight warps cover 32 rows x 64 columns
 * each with FP16 m16n8k16 MMA (FP32 accumulate). Weights are signed int8
 * bytes with one f16 row scale; both operands are converted to FP16 chunks
 * in shared memory, matching the small-batch per-channel path precision. */
__global__ __launch_bounds__(256, 2) void gemm_quant_w8_mma_large_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc weight,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int BStride = 72;
    __shared__ __align__(16) __half s_a[BM][BStride];
    __shared__ __align__(16) __half s_w[BN][BStride];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp_m = warp & 3u;
    const unsigned warp_n = warp >> 2;
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;
    const unsigned row = tid >> 1;
    const unsigned half = tid & 1u;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool a_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float acc[2][8][4] = {};
    for (uint64_t k0 = 0; k0 < k; k0 += BK) {
        {
            const uint64_t nrow = n0 + row;
            uint32_t* dst =
                reinterpret_cast<uint32_t*>(&s_w[row][half * 32u]);
            if (nrow < n) {
                const int8_t* src =
                    reinterpret_cast<const int8_t*>(weight.qdata) +
                    nrow * k + k0 + half * 32u;
                const uint4 q0 = load_uint4_safe(src, w_aligned);
                const uint4 q1 = load_uint4_safe(src + 16, w_aligned);
                const uint32_t sb = weight.scales[nrow];
                const uint32_t sp = sb | (sb << 16);
                uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                w8_decode_4bytes_half2(q0.x, sp, &w0, &w1);
                w8_decode_4bytes_half2(q0.y, sp, &w2, &w3);
                w8_decode_4bytes_half2(q0.z, sp, &w4, &w5);
                w8_decode_4bytes_half2(q0.w, sp, &w6, &w7);
                dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
                dst[4] = w4; dst[5] = w5; dst[6] = w6; dst[7] = w7;
                w8_decode_4bytes_half2(q1.x, sp, &w0, &w1);
                w8_decode_4bytes_half2(q1.y, sp, &w2, &w3);
                w8_decode_4bytes_half2(q1.z, sp, &w4, &w5);
                w8_decode_4bytes_half2(q1.w, sp, &w6, &w7);
                dst[8] = w0; dst[9] = w1; dst[10] = w2; dst[11] = w3;
                dst[12] = w4; dst[13] = w5; dst[14] = w6; dst[15] = w7;
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) dst[j] = 0u;
            }
        }
        {
            const uint64_t arow = m0 + row;
            uint32_t* dst =
                reinterpret_cast<uint32_t*>(&s_a[row][half * 32u]);
            if (arow < m) {
                const __nv_bfloat16* src =
                    a + arow * k + k0 + half * 32u;
                const uint4 r0 = load_uint4_safe(src, a_aligned);
                const uint4 r1 = load_uint4_safe(src + 8, a_aligned);
                const uint4 r2 = load_uint4_safe(src + 16, a_aligned);
                const uint4 r3 = load_uint4_safe(src + 24, a_aligned);
                dst[0] = bf16x2_to_f16x2_bits(r0.x);
                dst[1] = bf16x2_to_f16x2_bits(r0.y);
                dst[2] = bf16x2_to_f16x2_bits(r0.z);
                dst[3] = bf16x2_to_f16x2_bits(r0.w);
                dst[4] = bf16x2_to_f16x2_bits(r1.x);
                dst[5] = bf16x2_to_f16x2_bits(r1.y);
                dst[6] = bf16x2_to_f16x2_bits(r1.z);
                dst[7] = bf16x2_to_f16x2_bits(r1.w);
                dst[8] = bf16x2_to_f16x2_bits(r2.x);
                dst[9] = bf16x2_to_f16x2_bits(r2.y);
                dst[10] = bf16x2_to_f16x2_bits(r2.z);
                dst[11] = bf16x2_to_f16x2_bits(r2.w);
                dst[12] = bf16x2_to_f16x2_bits(r3.x);
                dst[13] = bf16x2_to_f16x2_bits(r3.y);
                dst[14] = bf16x2_to_f16x2_bits(r3.z);
                dst[15] = bf16x2_to_f16x2_bits(r3.w);
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) dst[j] = 0u;
            }
        }
        __syncthreads();
#pragma unroll
        for (int ksub = 0; ksub < BK; ksub += 16) {
            const unsigned ac0 = static_cast<unsigned>(ksub) + 2u * pair;
            const unsigned ac1 = ac0 + 8u;
            uint32_t af[2][4];
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const unsigned ar0 =
                    warp_m * 32u + static_cast<unsigned>(ms) * 16u + group;
                const unsigned ar1 = ar0 + 8u;
                af[ms][0] = load_shared_f16x2(&s_a[ar0][ac0]);
                af[ms][1] = load_shared_f16x2(&s_a[ar1][ac0]);
                af[ms][2] = load_shared_f16x2(&s_a[ar0][ac1]);
                af[ms][3] = load_shared_f16x2(&s_a[ar1][ac1]);
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned wr =
                    warp_n * 64u + static_cast<unsigned>(nt) * 8u + group;
                const uint32_t b0 = load_shared_f16x2(&s_w[wr][ac0]);
                const uint32_t b1 = load_shared_f16x2(&s_w[wr][ac1]);
#pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_f16_m16n8k16(acc[ms][nt], af[ms][0], af[ms][1],
                                     af[ms][2], af[ms][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const uint64_t row0 =
            m0 + warp_m * 32u + static_cast<unsigned>(ms) * 16u + group;
        const uint64_t row1 = row0 + 8u;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint64_t col0 =
                n0 + warp_n * 64u + static_cast<unsigned>(nt) * 8u +
                2u * pair;
            const uint64_t col1 = col0 + 1u;
            if (row0 < m) {
                __nv_bfloat16* p0 = out + row0 * n + col0;
                if (col1 < n &&
                    (reinterpret_cast<uintptr_t>(p0) & 3u) == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(p0) =
                        __floats2bfloat162_rn(acc[ms][nt][0],
                                              acc[ms][nt][1]);
                } else {
                    if (col0 < n) p0[0] = __float2bfloat16_rn(acc[ms][nt][0]);
                    if (col1 < n) p0[1] = __float2bfloat16_rn(acc[ms][nt][1]);
                }
            }
            if (row1 < m) {
                __nv_bfloat16* p1 = out + row1 * n + col0;
                if (col1 < n &&
                    (reinterpret_cast<uintptr_t>(p1) & 3u) == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(p1) =
                        __floats2bfloat162_rn(acc[ms][nt][2],
                                              acc[ms][nt][3]);
                } else {
                    if (col0 < n) p1[0] = __float2bfloat16_rn(acc[ms][nt][2]);
                    if (col1 < n) p1[1] = __float2bfloat16_rn(acc[ms][nt][3]);
                }
            }
        }
    }
#endif
}

template <int MaxTokens>
__global__ void gemm_quant_w8_smalln_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc weight,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x);
    const uint8_t* row_data = weight.qdata + row * k;
    const float row_scale = f16_bits_to_f32(weight.scales[row]);
    const bool w_aligned = (reinterpret_cast<uintptr_t>(row_data) & 7u) == 0;
    const bool a_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    __shared__ float s_part[8][MaxTokens];
    float acc[MaxTokens];
#pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        acc[t] = 0.0f;
    }
    for (uint64_t col = static_cast<uint64_t>(tid) * 8u; col < k;
         col += 256u * 8u) {
        float wv[8];
        if (w_aligned) {
            const uint2 packed =
                *reinterpret_cast<const uint2*>(row_data + col);
            const uint8_t bytes[8] = {
                static_cast<uint8_t>(packed.x & 0xFFu),
                static_cast<uint8_t>((packed.x >> 8) & 0xFFu),
                static_cast<uint8_t>((packed.x >> 16) & 0xFFu),
                static_cast<uint8_t>(packed.x >> 24),
                static_cast<uint8_t>(packed.y & 0xFFu),
                static_cast<uint8_t>((packed.y >> 8) & 0xFFu),
                static_cast<uint8_t>((packed.y >> 16) & 0xFFu),
                static_cast<uint8_t>(packed.y >> 24)};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wv[i] =
                    static_cast<float>(static_cast<int8_t>(bytes[i])) *
                    row_scale;
            }
        } else {
            const int8_t* src =
                reinterpret_cast<const int8_t*>(row_data + col);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wv[i] = static_cast<float>(src[i]) * row_scale;
            }
        }
        for (uint64_t t = 0; t < m; ++t) {
            float xv[8];
            const __nv_bfloat16* src = a + t * k + col;
            if (a_aligned) {
                const uint4 packed_a = *reinterpret_cast<const uint4*>(src);
                alignas(16) __nv_bfloat16 raw[8];
                memcpy(raw, &packed_a, 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[i] = __bfloat162float(raw[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[i] = __bfloat162float(src[i]);
                }
            }
            float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                p0 = fmaf(wv[i], xv[i], p0);
                p1 = fmaf(wv[i + 1], xv[i + 1], p1);
            }
            acc[t] += p0 + p1;
        }
    }
#pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        if (static_cast<uint64_t>(t) >= m) {
            break;
        }
        float sum = acc[t];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0) {
            s_part[warp][t] = sum;
        }
    }
    __syncthreads();
    if (tid < static_cast<unsigned>(m)) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_part[w][tid];
        }
        out[static_cast<uint64_t>(tid) * n + row] =
            __float2bfloat16_rn(total);
    }
}

/* Small-N canonical W4 decode GEMM: one 256-thread block per output row over
 * all m tokens. Each thread decodes 8 weights (one group32 quarter via four
 * threads) and reuses them across every token, then the block reduces its
 * per-token partial sums once. Keeps the tiny b/a GDN projections (n=32)
 * spread across every SM instead of a handful of row-chunk blocks. */
template <int MaxTokens>
__global__ void gemm_quant_w4_smalln_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc weight,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
    kestrel_pdl_trigger();
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x);
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const uint8_t* row_data = weight.qdata + row * row_bytes;
    const bool w_aligned = (reinterpret_cast<uintptr_t>(row_data) & 3u) == 0;
    const bool a_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    __shared__ float s_part[8][MaxTokens];
    float acc[MaxTokens];
#pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        acc[t] = 0.0f;
    }
    for (uint64_t col = static_cast<uint64_t>(tid) * 8u; col < k;
         col += 256u * 8u) {
        uint32_t packed = 0u;
        if (w_aligned) {
            packed = *reinterpret_cast<const uint32_t*>(row_data + (col >> 1));
        } else {
            const uint8_t* p = row_data + (col >> 1);
            packed = static_cast<uint32_t>(p[0]) |
                     (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) |
                     (static_cast<uint32_t>(p[3]) << 24);
        }
        const float scale =
            f16_bits_to_f32(weight.scales[row * groups + (col >> 5)]);
        float wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i] = int4_arith_to_f32((packed >> (4 * i)) & 0x0Fu) * scale;
        }
        for (uint64_t t = 0; t < m; ++t) {
            float xv[8];
            const __nv_bfloat16* src = a + t * k + col;
            if (a_aligned) {
                const uint4 packed_a = *reinterpret_cast<const uint4*>(src);
                alignas(16) __nv_bfloat16 raw[8];
                memcpy(raw, &packed_a, 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[i] = __bfloat162float(raw[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[i] = __bfloat162float(src[i]);
                }
            }
            float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                p0 = fmaf(wv[i], xv[i], p0);
                p1 = fmaf(wv[i + 1], xv[i + 1], p1);
            }
            acc[t] += p0 + p1;
        }
    }
#pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        if (static_cast<uint64_t>(t) >= m) {
            break;
        }
        float sum = acc[t];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0) {
            s_part[warp][t] = sum;
        }
    }
    __syncthreads();
    if (tid < static_cast<unsigned>(m)) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_part[w][tid];
        }
        out[static_cast<uint64_t>(tid) * n + row] =
            __float2bfloat16_rn(total);
    }
}

/* FP16 Tensor Core prefill GEMM for canonical W4 group-32 weights.
 * Block tile 64x64, K stage 32; eight warps each own 16 rows x 32 cols.
 * Weights (int4 * f16 group scale) and activations (compiled from BF16)
 * are held in FP16 for better mantissa precision than BF16. */
__global__ void gemm_quant_w4_mma_kernel(const __nv_bfloat16* __restrict__ a,
                                         WeightDesc weight,
                                         __nv_bfloat16* __restrict__ c,
                                         uint64_t m, uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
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
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool a_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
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
                const float scale = f16_bits_to_f32(
                    weight.scales[nrow * groups + (k0 >> 5)]);
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    const uint32_t byte =
                        (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
                    const float lo = int4_lut[byte & 0x0Fu] * scale;
                    const float hi = int4_lut[byte >> 4] * scale;
                    dst[p] = pack_f16x2(lo, hi);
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
                    uint4 first = v[0];
                    uint4 second = v[1];
                    memcpy(tmp, &first, 16);
                    memcpy(tmp + 8, &second, 16);
                } else {
                    memcpy(tmp, src, sizeof(tmp));
                }
                uint32_t* out = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat16* pair = tmp + j * 2;
                    out[j] = pack_f16x2(__bfloat162float(pair[0]),
                                        __bfloat162float(pair[1]));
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
            const uint32_t a0 = load_shared_f16x2(&s_a[ar0][ac0]);
            const uint32_t a1 = load_shared_f16x2(&s_a[ar1][ac0]);
            const uint32_t a2 = load_shared_f16x2(&s_a[ar0][ac1]);
            const uint32_t a3 = load_shared_f16x2(&s_a[ar1][ac1]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned wr = warp_n * 64 + nt * 8 + group;
                const uint32_t b0 =
                    load_shared_f16x2(&s_w[wr][ksub + 2 * pair]);
                const uint32_t b1 =
                    load_shared_f16x2(&s_w[wr][ksub + 2 * pair + 8]);
                mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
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
            if (col0 < n) {
                c[row0 * n + col0] = __float2bfloat16_rn(acc[nt][0]);
            }
            if (col1 < n) {
                c[row0 * n + col1] = __float2bfloat16_rn(acc[nt][1]);
            }
        }
        if (row1 < m) {
            if (col0 < n) {
                c[row1 * n + col0] = __float2bfloat16_rn(acc[nt][2]);
            }
            if (col1 < n) {
                c[row1 * n + col1] = __float2bfloat16_rn(acc[nt][3]);
            }
        }
    }
#endif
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

bool w4_int8_mma_supported() {
    static thread_local int cached_device = -1;
    static thread_local bool cached = false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (device == cached_device) {
        return cached;
    }
    int major = 0;
    cudaError_t error = cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, device);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        cached = false;
    } else {
        cached = major >= 9;
    }
    cached_device = device;
    return cached;
}

template <typename T, int kRowsPerWarp>
KestrelStatus launch_block_scaled_gemv_chunk(
    const WeightDesc& weight, const void* a, void* c, const void* bias,
    int has_bias, uint64_t n, uint64_t k, float alpha, float beta,
    cudaStream_t stream, int epilogue, float divisor) {
    const uint64_t needed =
        (n + kGemvWarps * kRowsPerWarp - 1) / (kGemvWarps * kRowsPerWarp);
    uint64_t blocks = needed;
    if (blocks == 0) {
        blocks = 1;
    }
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    gemm_quant_gemv_block_scaled_chunk_kernel<T, kRowsPerWarp>
        <<<static_cast<unsigned>(blocks), kGemvThreads, 0, stream>>>(
            static_cast<const T*>(a), weight, static_cast<T*>(c),
            static_cast<const T*>(bias), has_bias, n, k, alpha, beta,
            epilogue, divisor);
    return check_kernel_launch();
}


/* Single-token-tile NVFP4 MMA decode kernel (m in [1, 8]) with the same
 * per-output accumulation order as nvfp4_mma<1>. Activations are loaded before
 * the weight fragments, which keeps the read-only activation requests ahead of
 * the streaming weight loads when several projection kernels overlap through
 * programmatic dependent launch. */
template <int Warps>
__global__ void gemm_quant_nvfp4_mma_small_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc w,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
    kestrel_pdl_trigger();
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 16;
    float d[4] = {};
    const auto* scales = reinterpret_cast<const uint8_t*>(w.scales);
    for (uint64_t col = warp * 64 + pair * 16; col < k; col += 64 * Warps) {
        const uint64_t token = group;
        const uint4* ptr = reinterpret_cast<const uint4*>(
            a + (token < m ? token * k : 0) + col);
        const uint4 first = token < m ? ptr[0] : make_uint4(0, 0, 0, 0);
        const uint4 last = token < m ? ptr[1] : make_uint4(0, 0, 0, 0);
        const uint2 act[4] = {
            make_uint2(first.x, first.y), make_uint2(first.z, first.w),
            make_uint2(last.x, last.y), make_uint2(last.z, last.w)};
        uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
        uint32_t scale0 = 0u, scale1 = 0u;
        if (static_cast<int>(group) < 16 && row + group < n) {
            const uint64_t index = ((row + group) * k + col) >> 4;
            q0 = reinterpret_cast<const uint2*>(w.qdata)[index];
            scale0 = nvfp4_e4m3_to_bf16x2(scales[index]);
            q1 = reinterpret_cast<const uint2*>(w.qdata)[index + k / 2];
            scale1 = nvfp4_e4m3_to_bf16x2(scales[index + k / 2]);
        }
#pragma unroll
        for (int slice = 0; slice < 4; ++slice) {
            const unsigned shift = (slice & 1) * 16;
            const uint2 low = nvfp4_fragment_bf(
                (slice < 2 ? q0.x : q0.y) >> shift, scale0);
            const uint2 high = nvfp4_fragment_bf(
                (slice < 2 ? q1.x : q1.y) >> shift, scale1);
            const uint2 x = act[slice];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(low.x), "r"(high.x), "r"(low.y), "r"(high.y),
                  "r"(x.x), "r"(x.y));
        }
    }
    __shared__ float scratch[Warps][4][32];
#pragma unroll
    for (int j = 0; j < 4; ++j) scratch[warp][j][lane] = d[j];
    __syncthreads();
    for (unsigned j = warp; j < 4u; j += Warps) {
        const uint64_t token = pair * 2 + (j & 1);
        if (token < m) {
            const uint64_t channel = row + group + (j >= 2 ? 8 : 0);
            float sums[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sums[i] = scratch[2 * i][j][lane] +
                          scratch[2 * i + 1][j][lane];
            const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
            out[token * n + channel] =
                __float2bfloat16_rn(sum * w.global_scale);
        }
    }
#endif
}


/* Fixed-K small-M decode kernel (m in [1, 8], Warps=8) with the exact same
 * per-output accumulation order and warp reduction tree as
 * gemm_quant_nvfp4_mma_small_kernel<8>. Compile-time K and precomputed
 * weight/scale/activation base pointers let the fully unrolled loop issue
 * independent constant-offset loads without per-iteration 64-bit index math. */
template <int K>
__global__ void gemm_quant_nvfp4_mma_small_k_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc w,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n) {
#if __CUDA_ARCH__ >= 800
    kestrel_pdl_trigger();
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 16;
    const unsigned col0 = warp * 64 + pair * 16;
    const uint64_t wbase = ((row + group) * K + col0) >> 4;
    const uint2* wq0 = reinterpret_cast<const uint2*>(w.qdata) + wbase;
    const uint2* wq1 = wq0 + K / 2;
    const uint8_t* sc0 = reinterpret_cast<const uint8_t*>(w.scales) + wbase;
    const uint8_t* sc1 = sc0 + K / 2;
    const uint64_t token = group;
    const bool has_tok = token < m;
    const __nv_bfloat16* ap = a + (has_tok ? token * K : 0) + col0;
    constexpr int ITERS = K / 512;
    float d[4] = {};
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint2 q0 = wq0[it * 32];
        const uint2 q1 = wq1[it * 32];
        const uint32_t scale0 = nvfp4_e4m3_to_bf16x2(sc0[it * 32]);
        const uint32_t scale1 = nvfp4_e4m3_to_bf16x2(sc1[it * 32]);
        uint4 first = make_uint4(0, 0, 0, 0), last = make_uint4(0, 0, 0, 0);
        if (has_tok) {
            const uint4* ptr = reinterpret_cast<const uint4*>(ap + it * 512);
            first = ptr[0];
            last = ptr[1];
        }
        const uint2 act[4] = {
            make_uint2(first.x, first.y), make_uint2(first.z, first.w),
            make_uint2(last.x, last.y), make_uint2(last.z, last.w)};
#pragma unroll
        for (int slice = 0; slice < 4; ++slice) {
            const unsigned shift = (slice & 1) * 16;
            const uint2 low = nvfp4_fragment_bf(
                (slice < 2 ? q0.x : q0.y) >> shift, scale0);
            const uint2 high = nvfp4_fragment_bf(
                (slice < 2 ? q1.x : q1.y) >> shift, scale1);
            const uint2 x = act[slice];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(low.x), "r"(high.x), "r"(low.y), "r"(high.y),
                  "r"(x.x), "r"(x.y));
        }
    }
    __shared__ float scratch[8][4][32];
#pragma unroll
    for (int j = 0; j < 4; ++j) scratch[warp][j][lane] = d[j];
    __syncthreads();
    for (unsigned j = warp; j < 4u; j += 8u) {
        const uint64_t token2 = pair * 2 + (j & 1);
        if (token2 < m) {
            const uint64_t channel = row + group + (j >= 2 ? 8 : 0);
            if (channel < n) {
                float sums[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sums[i] = scratch[2 * i][j][lane] +
                              scratch[2 * i + 1][j][lane];
                const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                out[token2 * n + channel] =
                    __float2bfloat16_rn(sum * w.global_scale);
            }
        }
    }
#endif
}

/* Row-tiled variant of nvfp4_mma for small decode batches (m in [9, 16]).
 * Each block covers RowTiles*16 output channels for Tiles*8 tokens, reusing
 * the activation fragments across RowTiles channel tiles to cut L2 traffic
 * and keeping the same per-output accumulation order as nvfp4_mma. */
template <int Tiles, int RowTiles>
__global__ void gemm_quant_nvfp4_mma_rows_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc w,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
    kestrel_pdl_trigger();
    const uint64_t base = static_cast<uint64_t>(blockIdx.y) * (8 * Tiles);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t row0 = static_cast<uint64_t>(blockIdx.x) * (16 * RowTiles);
    float d[Tiles][RowTiles][4] = {};
    const auto* scales = reinterpret_cast<const uint8_t*>(w.scales);
    for (uint64_t col = warp * 64 + pair * 16; col < k; col += 512) {
        uint2 activations[Tiles][4];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const uint64_t token = base + t * 8 + group;
            const uint4* ptr = reinterpret_cast<const uint4*>(
                a + (token < m ? token * k : 0) + col);
            const uint4 first = token < m ? ptr[0] : make_uint4(0, 0, 0, 0);
            const uint4 last = token < m ? ptr[1] : make_uint4(0, 0, 0, 0);
            activations[t][0] = make_uint2(first.x, first.y);
            activations[t][1] = make_uint2(first.z, first.w);
            activations[t][2] = make_uint2(last.x, last.y);
            activations[t][3] = make_uint2(last.z, last.w);
        }
#pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
            const uint64_t row = row0 + r * 16;
            const uint64_t index = ((row + group) * k + col) >> 4;
            const uint2 q0 = reinterpret_cast<const uint2*>(w.qdata)[index];
            const uint2 q1 =
                reinterpret_cast<const uint2*>(w.qdata)[index + k / 2];
            const uint32_t scale0 = nvfp4_e4m3_to_bf16x2(scales[index]);
            const uint32_t scale1 = nvfp4_e4m3_to_bf16x2(scales[index + k / 2]);
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                const unsigned shift = (slice & 1) * 16;
                const uint2 low = nvfp4_fragment_bf(
                    (slice < 2 ? q0.x : q0.y) >> shift, scale0);
                const uint2 high = nvfp4_fragment_bf(
                    (slice < 2 ? q1.x : q1.y) >> shift, scale1);
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    const uint2 x = activations[t][slice];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d[t][r][0]), "+f"(d[t][r][1]), "+f"(d[t][r][2]),
                          "+f"(d[t][r][3])
                        : "r"(low.x), "r"(high.x), "r"(low.y), "r"(high.y),
                          "r"(x.x), "r"(x.y));
                }
            }
        }
    }
    __shared__ float scratch[Tiles][RowTiles][8][4][32];
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scratch[t][r][warp][j][lane] = d[t][r][j];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned fragment = warp; fragment < Tiles * RowTiles * 4;
         fragment += 8) {
        const unsigned rem = fragment % (RowTiles * 4);
        const unsigned t = fragment / (RowTiles * 4);
        const unsigned r = rem / 4;
        const unsigned j = rem % 4;
        const uint64_t token = base + t * 8 + pair * 2 + (j & 1);
        if (token < m) {
            const uint64_t channel =
                row0 + r * 16 + group + (j >= 2 ? 8 : 0);
            if (channel < n) {
                float sums[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sums[i] = scratch[t][r][2 * i][j][lane] +
                              scratch[t][r][2 * i + 1][j][lane];
                }
                const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                out[token * n + channel] =
                    __float2bfloat16_rn(sum * w.global_scale);
            }
        }
    }
#endif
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
                                         cudaStream_t stream,
                                         int epilogue = 0,
                                         float divisor = 1.0f) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (epilogue == 0 && m >= 1 && m <= 16 && n > 0 &&
            ((weight.kind == KESTREL_QUANT_BLOCK_SCALED ||
              weight.kind == KESTREL_QUANT_PER_CHANNEL)) &&
            (k % 32) == 0 && k >= 32 && alpha == 1.0f &&
            (beta == 0.0f ||
             (weight.kind == KESTREL_QUANT_PER_CHANNEL && beta == 1.0f &&
              m <= 8)) &&
            has_bias == 0 &&
            (reinterpret_cast<uintptr_t>(weight.scales) & 1u) == 0) {
            if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
                if (n < 256) {
                    const dim3 grid(static_cast<unsigned>(n));
                    const bool use_pdl =
                        pdl_should_overlap(stream, m, n, k, a, c,
                                           weight.qdata, weight.scales);
                    if (m <= 8) {
                        return pdl_launch_status(pdl_launch_kernel(
                            use_pdl, grid, dim3(256), 0, stream,
                            gemm_quant_w4_smalln_kernel<8>,
                            static_cast<const __nv_bfloat16*>(a), weight,
                            static_cast<__nv_bfloat16*>(c), m, n, k));
                    }
                    return pdl_launch_status(pdl_launch_kernel(
                        use_pdl, grid, dim3(256), 0, stream,
                        gemm_quant_w4_smalln_kernel<16>,
                        static_cast<const __nv_bfloat16*>(a), weight,
                        static_cast<__nv_bfloat16*>(c), m, n, k));
                }
                if (((n % 16) == 0 ||
                     (weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
                      (k % 64) == 0)) &&
                    (reinterpret_cast<uintptr_t>(weight.qdata) & 7u) == 0 &&
                    (reinterpret_cast<uintptr_t>(a) & 15u) == 0) {
                    const uint64_t rows = (m <= 8) ? 8u : 16u;
                    const bool wide_channels = n >= 2048;
                    const uint64_t channel_tile =
                        (rows == 16u && n >= 4096) ? 64u
                        : (wide_channels ? 32u : 16u);
                    const dim3 grid(
                        static_cast<unsigned>((n + channel_tile - 1) /
                                              channel_tile),
                        static_cast<unsigned>((m + rows - 1) / rows));
                    const bool use_pdl =
                        pdl_should_overlap(stream, m, n, k, a, c,
                                           weight.qdata, weight.scales);
                    if (channel_tile == 64u) {
                        return pdl_launch_status(pdl_launch_kernel(
                            use_pdl, grid, dim3(256), 0, stream,
                            gemm_quant_w4_mma_reg_kernel<2, 4>,
                            static_cast<const __nv_bfloat16*>(a), weight,
                            static_cast<__nv_bfloat16*>(c), m, n, k));
                    } else if (wide_channels) {
                        if (rows == 8u) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_w4_mma_reg_kernel<1, 2>,
                                static_cast<const __nv_bfloat16*>(a), weight,
                                static_cast<__nv_bfloat16*>(c), m, n, k));
                        } else {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_w4_mma_reg_kernel<2, 2>,
                                static_cast<const __nv_bfloat16*>(a), weight,
                                static_cast<__nv_bfloat16*>(c), m, n, k));
                        }
                    } else {
                        if (rows == 8u) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_w4_mma_reg_kernel<1, 1>,
                                static_cast<const __nv_bfloat16*>(a), weight,
                                static_cast<__nv_bfloat16*>(c), m, n, k));
                        } else {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_w4_mma_reg_kernel<2, 1>,
                                static_cast<const __nv_bfloat16*>(a), weight,
                                static_cast<__nv_bfloat16*>(c), m, n, k));
                        }
                    }
                }
            } else {
                if (n < 256) {
                    const dim3 grid(static_cast<unsigned>(n));
                    if (m <= 8) {
                        gemm_quant_w8_smalln_kernel<8>
                            <<<grid, 256, 0, stream>>>(
                                static_cast<const __nv_bfloat16*>(a), weight,
                                static_cast<__nv_bfloat16*>(c), m, n, k);
                    } else {
                        gemm_quant_w8_smalln_kernel<16>
                            <<<grid, 256, 0, stream>>>(
                                static_cast<const __nv_bfloat16*>(a), weight,
                                static_cast<__nv_bfloat16*>(c), m, n, k);
                    }
                    return check_kernel_launch();
                }
                if ((n % 16) == 0 &&
                    (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0 &&
                    (reinterpret_cast<uintptr_t>(a) & 15u) == 0) {
                    const bool wide_channels = n >= 2048;
                    const uint64_t rows = (m <= 8) ? 8u : 16u;
                    const uint64_t channel_tile =
                        rows == 8u ? 16u : (wide_channels ? 32u : 16u);
                    const dim3 grid(
                        static_cast<unsigned>((n + channel_tile - 1) /
                                              channel_tile),
                        static_cast<unsigned>((m + rows - 1) / rows));
                    if (rows == 8u) {
                        if (n < 1024) {
                            if (beta == 0.0f) {
                                gemm_quant_w8_mma_reg_kernel<1, 1, 16, false>
                                    <<<grid, 512, 0, stream>>>(
                                        static_cast<const __nv_bfloat16*>(a),
                                        weight,
                                        static_cast<__nv_bfloat16*>(c), m, n,
                                        k);
                            } else {
                                gemm_quant_w8_mma_reg_kernel<1, 1, 16, true>
                                    <<<grid, 512, 0, stream>>>(
                                        static_cast<const __nv_bfloat16*>(a),
                                        weight,
                                        static_cast<__nv_bfloat16*>(c), m, n,
                                        k);
                            }
                        } else {
                            if (beta == 0.0f) {
                                gemm_quant_w8_mma_reg_kernel<1, 1, 8, false>
                                    <<<grid, 256, 0, stream>>>(
                                        static_cast<const __nv_bfloat16*>(a),
                                        weight,
                                        static_cast<__nv_bfloat16*>(c), m, n,
                                        k);
                            } else {
                                gemm_quant_w8_mma_reg_kernel<1, 1, 8, true>
                                    <<<grid, 256, 0, stream>>>(
                                        static_cast<const __nv_bfloat16*>(a),
                                        weight,
                                        static_cast<__nv_bfloat16*>(c), m, n,
                                        k);
                            }
                        }
                    } else if (wide_channels) {
                        gemm_quant_w8_mma_reg_kernel<2, 2>
                            <<<grid, 256, 0, stream>>>(
                                static_cast<const __nv_bfloat16*>(a),
                                weight, static_cast<__nv_bfloat16*>(c), m,
                                n, k);
                    } else {
                        gemm_quant_w8_mma_reg_kernel<2, 1>
                            <<<grid, 256, 0, stream>>>(
                                static_cast<const __nv_bfloat16*>(a),
                                weight, static_cast<__nv_bfloat16*>(c), m,
                                n, k);
                    }
                    return check_kernel_launch();
                }
            }
        }
    }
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
                static_cast<const T*>(bias), has_bias, n, k, alpha, beta, 0,
                epilogue, divisor);
            return check_kernel_launch();
        }
        const size_t full_shared_bytes =
            static_cast<size_t>(k + ((k >> 5) << 2) + 4) * sizeof(float);
        const bool shared_ok = k <= (1ull << 18) &&
                               full_shared_bytes <= kDefaultDynamicSharedBytes;
        const int use_shared = shared_ok ? 1 : 0;
        const size_t shared_bytes = shared_ok ? full_shared_bytes : 0;
        if (weight.kind == KESTREL_QUANT_BLOCK_SCALED && (k % 32) == 0 &&
            (k >> 5) > 16) {
            if (n >= 2048) {
                return launch_block_scaled_gemv_chunk<T, 4>(
                    weight, a, c, bias, has_bias, n, k, alpha, beta, stream,
                    epilogue, divisor);
            }
            if (n >= 512) {
                return launch_block_scaled_gemv_chunk<T, 2>(
                    weight, a, c, bias, has_bias, n, k, alpha, beta, stream,
                    epilogue, divisor);
            }
            return launch_block_scaled_gemv_chunk<T, 1>(
                weight, a, c, bias, has_bias, n, k, alpha, beta, stream,
                epilogue, divisor);
        }
        const bool narrow_kind =
            (weight.kind == KESTREL_QUANT_BLOCK_SCALED && k % 32 == 0) ||
            (weight.kind == KESTREL_QUANT_PER_CHANNEL && k % 16 == 0);
        const uint64_t items =
            weight.kind == KESTREL_QUANT_BLOCK_SCALED
                ? k >> 5
                : (weight.kind == KESTREL_QUANT_PER_CHANNEL ? k >> 4 : 0);
        if (narrow_kind && items > 0 && items <= 16) {
            const int width = items <= 8 ? 8 : 16;
            const uint64_t rows_per_warp = 32 / static_cast<unsigned>(width);
            const uint64_t narrow = (n + kGemvWarps * rows_per_warp - 1) /
                                    (kGemvWarps * rows_per_warp);
            const unsigned narrow_blocks = static_cast<unsigned>(
                narrow > 65535u ? 65535u : narrow);
            if (width == 8) {
                gemm_quant_gemv_narrow_kernel<T, 8>
                    <<<narrow_blocks, kGemvThreads, shared_bytes, stream>>>(
                        static_cast<const T*>(a), weight,
                        static_cast<T*>(c), static_cast<const T*>(bias),
                        has_bias, n, k, alpha, beta, use_shared, epilogue,
                        divisor);
            } else {
                gemm_quant_gemv_narrow_kernel<T, 16>
                    <<<narrow_blocks, kGemvThreads, shared_bytes, stream>>>(
                        static_cast<const T*>(a), weight,
                        static_cast<T*>(c), static_cast<const T*>(bias),
                        has_bias, n, k, alpha, beta, use_shared, epilogue,
                        divisor);
            }
            return check_kernel_launch();
        }
        gemm_quant_gemv_kernel<T><<<blocks, kGemvThreads, shared_bytes,
                                     stream>>>(
            static_cast<const T*>(a), weight, static_cast<T*>(c),
            static_cast<const T*>(bias), has_bias, n, k, alpha, beta,
            use_shared, epilogue, divisor);
        return check_kernel_launch();
    }
    if (epilogue != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (m >= 2 && m <= 16 && n > 0 &&
            weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
            (k % 128) == 0 && k >= 128 && alpha == 1.0f && beta == 0.0f &&
            has_bias == 0 &&
            (reinterpret_cast<uintptr_t>(a) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.scales) & 1u) == 0 &&
            n >= 1536) {
            if (n <= 4096) {
                const dim3 grid(static_cast<unsigned>((n + 63) / 64));
                gemm_quant_w4_mma_small_kernel<64>
                    <<<grid, 128, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(a), weight,
                        static_cast<__nv_bfloat16*>(c), m, n, k);
            } else {
                const dim3 grid(static_cast<unsigned>((n + 127) / 128));
                gemm_quant_w4_mma_small_kernel<128>
                    <<<grid, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(a), weight,
                        static_cast<__nv_bfloat16*>(c), m, n, k);
            }
            return check_kernel_launch();
        }
    }
    if (m >= 2 && m <= 16 && n > 0 &&
        weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
        (k % 32) == 0 && alpha == 1.0f && beta == 0.0f &&
        has_bias == 0) {
        const uint64_t needed = (n + kGemvWarps - 1) / kGemvWarps;
        const unsigned blocks = static_cast<unsigned>(
            needed > 65535u ? 65535u : needed);
        if (m <= 8) {
            gemm_quant_gemv_batch_kernel<T, 8>
                <<<blocks, kGemvThreads, 0, stream>>>(
                    static_cast<const T*>(a), weight, static_cast<T*>(c), m,
                    n, k);
        } else {
            gemm_quant_gemv_batch_kernel<T, 16>
                <<<blocks, kGemvThreads, 0, stream>>>(
                    static_cast<const T*>(a), weight, static_cast<T*>(c), m,
                    n, k);
        }
        return check_kernel_launch();
    }
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (m >= 17 && n >= 128 &&
            weight.kind == KESTREL_QUANT_PER_CHANNEL &&
            (k % 64) == 0 && alpha == 1.0f && beta == 0.0f &&
            has_bias == 0 &&
            (reinterpret_cast<uintptr_t>(a) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.scales) & 1u) == 0) {
            const uint64_t m_tiles = (m + 127u) / 128u;
            const uint64_t n_tiles = (n + 127u) / 128u;
            if (m_tiles != 0 && n_tiles != 0 && m_tiles <= 65535u &&
                m_tiles * n_tiles <= 0x7FFFFFFFull) {
                const dim3 grid(static_cast<unsigned>(n_tiles),
                                static_cast<unsigned>(m_tiles));
                gemm_quant_w8_mma_large_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(a), weight,
                    static_cast<__nv_bfloat16*>(c), m, n, k);
                return check_kernel_launch();
            }
        }
        if (m >= 64 && n >= 128 &&
            weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
            (k % 64) == 0 && k >= 1024 && alpha == 1.0f && beta == 0.0f &&
            has_bias == 0 &&
            (reinterpret_cast<uintptr_t>(a) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.qdata) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.scales) & 1u) == 0 &&
            w4_int8_mma_supported()) {
            const uint64_t m_tiles = (m + 127) / 128;
            const uint64_t n_tiles = (n + 127) / 128;
            if (m_tiles <= 0x7FFFFFFFull / 8u &&
                m_tiles * n_tiles <= 0x7FFFFFFFull) {
                const unsigned blocks =
                    static_cast<unsigned>(m_tiles * n_tiles);
                gemm_quant_w4_int8_pipe_kernel<<<blocks, 512, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(a), weight,
                    static_cast<__nv_bfloat16*>(c), m, n, k,
                    static_cast<int>(m_tiles), static_cast<int>(n_tiles));
                return check_kernel_launch();
            }
        }
        if (m >= 17 && n >= 128 &&
            weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
            (k % 32) == 0 && alpha == 1.0f && beta == 0.0f &&
            has_bias == 0 && (m + 63) / 64 <= 65535u &&
            (reinterpret_cast<uintptr_t>(a) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0) {
            const dim3 grid(static_cast<unsigned>((n + 127) / 128),
                            static_cast<unsigned>((m + 63) / 64));
            gemm_quant_w4_mma_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a), weight,
                static_cast<__nv_bfloat16*>(c), m, n, k);
            return check_kernel_launch();
        }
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


#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define KESTREL_QP_FP4_MMA_DEVICE 1
#else
#define KESTREL_QP_FP4_MMA_DEVICE 0
#endif

constexpr int kQpFp4BlockM = 128;
constexpr int kQpFp4BlockN = 128;
constexpr int kQpFp4BlockK = 128;
constexpr int kQpFp4CodeStride = kQpFp4BlockK / 2 + 16;
constexpr int kQpFp4ScaleStride = kQpFp4BlockK / 16;
constexpr int kQpEpiRowStride = 136; /* 128 bf16 cols + 8 pad (16B aligned) */

struct alignas(16) QpFp4Stage {
    alignas(16) uint8_t a_codes[kQpFp4BlockM][kQpFp4CodeStride];
    alignas(16) uint8_t b_codes[kQpFp4BlockN][kQpFp4CodeStride];
    alignas(8) uint8_t a_scales[kQpFp4BlockM][kQpFp4ScaleStride];
    alignas(8) uint8_t b_scales[kQpFp4BlockN][kQpFp4ScaleStride];
};

static_assert(sizeof(QpFp4Stage) == 22528, "unexpected qp fp4 stage size");
static_assert(alignof(QpFp4Stage) == 16, "unexpected qp fp4 stage align");
static_assert(2 * sizeof(QpFp4Stage) >=
                  128 * kQpEpiRowStride * 2,
              "epilogue staging tile must fit in the shared stage buffers");

__device__ __forceinline__ uint32_t qp_fp4_shared_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void qp_fp4_cp_async_16(void* dst, const void* src,
                                                   bool valid,
                                                   const void* safe_src) {
    const uint32_t dst_addr = qp_fp4_shared_addr(dst);
    const void* src_ptr = valid ? src : safe_src;
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst_addr), "l"(src_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void qp_fp4_cp_async_8(void* dst, const void* src,
                                                  bool valid,
                                                  const void* safe_src) {
    const uint32_t dst_addr = qp_fp4_shared_addr(dst);
    const void* src_ptr = valid ? src : safe_src;
    const int src_bytes = valid ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :
        : "r"(dst_addr), "l"(src_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void qp_fp4_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void qp_fp4_cp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void qp_fp4_mma_m16n8k64(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if KESTREL_QP_FP4_MMA_DEVICE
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

__device__ __forceinline__ void qp_fp4_ldmatrix_x4(uint32_t d[4],
                                                   uint32_t addr) {
#if KESTREL_QP_FP4_MMA_DEVICE
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(addr));
#else
    (void)d; (void)addr;
#endif
}

__device__ __forceinline__ void qp_fp4_ldmatrix_x2(uint32_t& d0, uint32_t& d1,
                                                   uint32_t addr) {
#if KESTREL_QP_FP4_MMA_DEVICE
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(d0), "=r"(d1)
        : "r"(addr));
#else
    (void)d0; (void)d1; (void)addr;
#endif
}

/* Loads one 128x128 K-stage (BK=128) with 256 threads. */
__device__ __forceinline__ void qp_fp4_load_stage(
    QpFp4Stage* stage, const uint8_t* a_codes, const uint8_t* a_scales,
    const uint8_t* w_codes, const uint8_t* w_scales, uint32_t block_m,
    uint32_t m, uint32_t block_n, uint32_t n, uint32_t k, uint32_t k0) {
    const unsigned tid = threadIdx.x;
    const uint32_t row_bytes = k >> 1;
    const uint32_t scale_row = k >> 4;
    const uint32_t pos0 = tid >> 2;
    const uint32_t seg = tid & 3u;
    const uint32_t byte_off = (k0 >> 1) + seg * 16u;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t pos = pos0 + static_cast<uint32_t>(pass) * 64u;
        const uint32_t row = block_m + pos;
        const bool valid = row < m && (k0 < k);
        qp_fp4_cp_async_16(&stage->a_codes[pos][seg * 16u],
                           a_codes + static_cast<size_t>(row) * row_bytes +
                               byte_off,
                           valid, a_codes);
        const uint32_t brow = block_n + pos;
        const bool bvalid = brow < n && (k0 < k);
        qp_fp4_cp_async_16(&stage->b_codes[pos][seg * 16u],
                           w_codes + static_cast<size_t>(brow) * row_bytes +
                               byte_off,
                           bvalid, w_codes);
    }
    if (tid < 128u) {
        const uint32_t row = block_m + tid;
        const uint32_t brow = block_n + tid;
        const uint32_t soff = k0 >> 4;
        const bool valid = row < m && (soff + 8u <= scale_row) && (k0 < k);
        qp_fp4_cp_async_8(&stage->a_scales[tid][0],
                          a_scales + static_cast<size_t>(row) * scale_row +
                              soff,
                          valid, a_scales);
        const bool bvalid =
            brow < n && (soff + 8u <= scale_row) && (k0 < k);
        qp_fp4_cp_async_8(&stage->b_scales[tid][0],
                          w_scales + static_cast<size_t>(brow) * scale_row +
                              soff,
                          bvalid, w_scales);
    }
}

/* Eight warps cover 128x128: warp_m=warp&3 owns 32 rows (two m16 tiles),
 * warp_n=warp>>2 owns 64 columns. B fragments are loaded with ldmatrix.x2
 * and reused across the two M tiles. */
__device__ __forceinline__ void qp_fp4_compute_stage(
    const QpFp4Stage* stage, unsigned warp_m, unsigned warp_n, unsigned lane,
    uint32_t k, uint32_t k0, float acc[2][8][4]) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned row_base = warp_m * 32u;
    const unsigned col_base = warp_n * 64u;
    const unsigned matrix = lane >> 3;
    const unsigned row_in8 = lane & 7u;
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const uint32_t chunk_k = k0 + static_cast<uint32_t>(chunk) * 64u;
        if (chunk_k >= k) {
            break;
        }
        uint32_t af[2][4] = {};
        uint32_t sfa[2];
#pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const unsigned arow_addr =
                row_base + ms * 16u + ((matrix & 1u) ? 8u : 0u) + row_in8;
            const unsigned lseg = chunk * 2u + ((matrix >> 1) & 1u);
            const uint32_t aaddr =
                qp_fp4_shared_addr(&stage->a_codes[arow_addr][lseg * 16u]);
            qp_fp4_ldmatrix_x4(af[ms], aaddr);
            const unsigned arow0 = row_base + ms * 16u + g;
            const unsigned arow1 = arow0 + 8u;
            const unsigned srow = (t == 1u) ? arow1 : arow0;
            sfa[ms] = *reinterpret_cast<const uint32_t*>(
                &stage->a_scales[srow][static_cast<unsigned>(chunk) * 4u]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned brow_base = col_base + static_cast<unsigned>(j) * 8u;
            const unsigned prov_matrix = (lane < 16u) ? (lane >> 3) : 0u;
            const unsigned prow = brow_base + row_in8;
            const unsigned pseg = chunk * 2u + prov_matrix;
            const uint32_t baddr =
                qp_fp4_shared_addr(&stage->b_codes[prow][pseg * 16u]);
            uint32_t b0 = 0, b1 = 0;
            qp_fp4_ldmatrix_x2(b0, b1, baddr);
            const unsigned brow = brow_base + g;
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(
                &stage->b_scales[brow][static_cast<unsigned>(chunk) * 4u]);
            qp_fp4_mma_m16n8k64(acc[0][j], af[0][0], af[0][1], af[0][2],
                                af[0][3], b0, b1, sfa[0], sfb);
            qp_fp4_mma_m16n8k64(acc[1][j], af[1][0], af[1][1], af[1][2],
                                af[1][3], b0, b1, sfa[1], sfb);
        }
    }
}

template <typename OutT>
__device__ __forceinline__ void qp_fp4_scalar_epilogue(
    const float acc[2][8][4], const float* a_row_global,
    const WeightDesc& weight, OutT* out, uint32_t m, uint32_t n,
    uint32_t block_m, uint32_t block_n, unsigned warp_m, unsigned warp_n,
    unsigned lane) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint32_t colbase = block_n + warp_n * 64u + t * 2u;
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const uint32_t row0 = block_m + warp_m * 32u + ms * 16u + g;
        const uint32_t row1 = row0 + 8u;
        if (row0 < m) {
            const float scale = a_row_global[row0] * w_scale;
            OutT* rowp = out + static_cast<size_t>(row0) * n;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t c = colbase + static_cast<unsigned>(j) * 8u;
                if (c < n) store_float(rowp + c, acc[ms][j][0] * scale);
                if (c + 1u < n)
                    store_float(rowp + c + 1u, acc[ms][j][1] * scale);
            }
        }
        if (row1 < m) {
            const float scale = a_row_global[row1] * w_scale;
            OutT* rowp = out + static_cast<size_t>(row1) * n;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t c = colbase + static_cast<unsigned>(j) * 8u;
                if (c < n) store_float(rowp + c, acc[ms][j][2] * scale);
                if (c + 1u < n)
                    store_float(rowp + c + 1u, acc[ms][j][3] * scale);
            }
        }
    }
}

/* BF16 epilogue stages the 128x128 tile in shared memory and writes fully
 * coalesced 16-byte chunks (the accumulator fragment layout otherwise
 * produces partial 16-byte row chunks and expensive write allocation). */
__device__ __forceinline__ void qp_fp4_staged_epilogue_bf16(
    const float acc[2][8][4], const float* a_row_global,
    const WeightDesc& weight, __nv_bfloat16* out, uint32_t m, uint32_t n,
    uint32_t block_m, uint32_t block_n, unsigned warp_m, unsigned warp_n,
    unsigned lane, unsigned tid, __nv_bfloat16* tile) {
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const uint32_t colbase_local = warp_n * 64u + t * 2u;
    const float w_scale = weight.global_scale;
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const uint32_t r0 = block_m + warp_m * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const uint32_t lr0 = warp_m * 32u + ms * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        if (r0 < m) {
            const float scale = a_row_global[r0] * w_scale;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t lc =
                    colbase_local + static_cast<unsigned>(j) * 8u;
                const __nv_bfloat162 h2 = __floats2bfloat162_rn(
                    acc[ms][j][0] * scale, acc[ms][j][1] * scale);
                *reinterpret_cast<uint32_t*>(
                    &tile[lr0 * kQpEpiRowStride + lc]) =
                    *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
        if (r1 < m) {
            const float scale = a_row_global[r1] * w_scale;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t lc =
                    colbase_local + static_cast<unsigned>(j) * 8u;
                const __nv_bfloat162 h2 = __floats2bfloat162_rn(
                    acc[ms][j][2] * scale, acc[ms][j][3] * scale);
                *reinterpret_cast<uint32_t*>(
                    &tile[lr1 * kQpEpiRowStride + lc]) =
                    *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
    }
    __syncthreads();
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) && ((n & 7u) == 0u);
    for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
        const uint32_t r = idx >> 4;
        const uint32_t cc = (idx & 15u) * 8u;
        const uint32_t grow = block_m + r;
        if (grow >= m) continue;
        const uint32_t gcol = block_n + cc;
        if (aligned16 && gcol + 8u <= n) {
            const uint4 v = *reinterpret_cast<const uint4*>(
                &tile[r * kQpEpiRowStride + cc]);
            *reinterpret_cast<uint4*>(out + static_cast<size_t>(grow) * n +
                                      gcol) = v;
        } else {
            for (uint32_t q = 0; q < 8u; ++q) {
                if (gcol + q < n) {
                    out[static_cast<size_t>(grow) * n + gcol + q] =
                        tile[r * kQpEpiRowStride + cc + q];
                }
            }
        }
    }
}

template <typename OutT>
__global__ __launch_bounds__(256, 2) void qp_fp4_gemm_128_kernel(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ a_row_global, WeightDesc weight,
    OutT* __restrict__ out, uint64_t m64, uint64_t n64, uint64_t k64) {
#if KESTREL_QP_FP4_MMA_DEVICE
    __shared__ __align__(16) unsigned char smem[2 * sizeof(QpFp4Stage)];
    QpFp4Stage* stages = reinterpret_cast<QpFp4Stage*>(smem);
    const uint32_t m = static_cast<uint32_t>(m64);
    const uint32_t n = static_cast<uint32_t>(n64);
    const uint32_t k = static_cast<uint32_t>(k64);
    const uint8_t* w_codes = weight.qdata;
    const uint8_t* w_scales = reinterpret_cast<const uint8_t*>(weight.scales);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warp_m = warp & 3u;
    const unsigned warp_n = warp >> 2;
    const uint32_t block_n = blockIdx.x * 128u;
    const uint32_t block_m = blockIdx.y * 128u;
    float acc[2][8][4] = {};
    const uint32_t num = k / kQpFp4BlockK;
    if (num > 0) {
        qp_fp4_load_stage(&stages[0], a_codes, a_scales, w_codes, w_scales,
                          block_m, m, block_n, n, k, 0);
        qp_fp4_cp_commit();
        qp_fp4_cp_wait_all();
        __syncthreads();
        for (uint32_t s = 0; s < num; ++s) {
            QpFp4Stage* cur = &stages[s & 1u];
            if (s + 1 < num) {
                qp_fp4_load_stage(&stages[(s + 1) & 1u], a_codes, a_scales,
                                  w_codes, w_scales, block_m, m, block_n, n, k,
                                  (s + 1) * kQpFp4BlockK);
                qp_fp4_cp_commit();
            }
            qp_fp4_compute_stage(cur, warp_m, warp_n, lane, k,
                                 s * kQpFp4BlockK, acc);
            if (s + 1 < num) {
                qp_fp4_cp_wait_all();
                __syncthreads();
            }
        }
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        __syncthreads();
        __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
        qp_fp4_staged_epilogue_bf16(acc, a_row_global, weight, out, m, n,
                                    block_m, block_n, warp_m, warp_n, lane,
                                    tid, tile);
    } else {
        qp_fp4_scalar_epilogue(acc, a_row_global, weight, out, m, n, block_m,
                               block_n, warp_m, warp_n, lane);
    }
#else
    (void)a_codes; (void)a_scales; (void)a_row_global; (void)weight;
    (void)out; (void)m64; (void)n64; (void)k64;
#endif
}

/* ---- NVFP4 activation quantizer (BF16 dense prefill path) -------------- */
constexpr float kQpActTargetMaxScale = 256.0f;

#if KESTREL_QP_FP4_MMA_DEVICE
__device__ __forceinline__ uint8_t qp_fp4_f32_to_e4m3(float value) {
    uint16_t packed = 0;
    asm("{ .reg .b16 t;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\n"
        "  mov.b16 %0, t; }\n"
        : "=h"(packed)
        : "f"(value), "f"(0.0f));
    return static_cast<uint8_t>(packed);
}

__device__ __forceinline__ uint8_t qp_fp4_pack_e2m1x2(float lo, float hi) {
    uint16_t packed = 0;
    asm("{ .reg .b8 t;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n"
        "  mov.b16 %0, {t, 0}; }\n"
        : "=h"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(packed);
}

__device__ __forceinline__ float qp_fp4_finite_or_zero(float value) {
    return isfinite(value) ? value : 0.0f;
}
#endif

__global__ __launch_bounds__(256, 4) void qp_nvfp4_quantize_bf16_kernel(
    const __nv_bfloat16* __restrict__ input, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ row_globals,
    uint32_t rows, uint32_t cols) {
#if KESTREL_QP_FP4_MMA_DEVICE
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const __nv_bfloat16* src = input + static_cast<size_t>(row) * cols;
    __shared__ float warp_max[8];
    float local_max = 0.0f;
    for (uint32_t col = tid * 8u; col < cols; col += 256u * 8u) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src + col);
        alignas(16) __nv_bfloat16 vals[8];
        memcpy(vals, &raw, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v =
                qp_fp4_finite_or_zero(__bfloat162float(vals[i]));
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(
            local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
    }
    if (lane == 0u) {
        warp_max[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0u) {
        float total = lane < 8u ? warp_max[lane] : 0.0f;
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
        const float candidate = row_amax / (6.0f * kQpActTargetMaxScale);
        if (candidate > 0.0f && isfinite(candidate)) {
            global_scale = candidate;
        }
    }
    if (tid == 0u) {
        row_globals[row] = global_scale;
    }
    const uint32_t groups = cols >> 4;
    const uint32_t row_code_bytes = cols >> 1;
    uint8_t* row_codes = codes + static_cast<size_t>(row) * row_code_bytes;
    uint8_t* row_scales = scales + static_cast<size_t>(row) * groups;
    const unsigned lane4 = tid & 3u;
    for (uint32_t g = tid >> 2; g < groups; g += 64u) {
        const uint2 raw = *reinterpret_cast<const uint2*>(
            src + (g << 4) + lane4 * 4u);
        alignas(8) __nv_bfloat16 vals[4];
        memcpy(vals, &raw, 8);
        float xf[4];
        float group_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xf[i] = qp_fp4_finite_or_zero(__bfloat162float(vals[i]));
            group_max = fmaxf(group_max, fabsf(xf[i]));
        }
        group_max = fmaxf(
            group_max, __shfl_xor_sync(0xFFFFFFFFu, group_max, 1, 4));
        group_max = fmaxf(
            group_max, __shfl_xor_sync(0xFFFFFFFFu, group_max, 2, 4));
        uint8_t scale_byte = 0;
        if (group_max > 0.0f) {
            const float raw_scale =
                group_max / (6.0f * global_scale);
            scale_byte = qp_fp4_f32_to_e4m3(raw_scale);
            if (scale_byte == 0u) {
                scale_byte = 1u;
            }
        }
        if (lane4 == 0u) {
            row_scales[g] = scale_byte;
        }
        const float decoded_scale =
            native_decode_e4m3(scale_byte) * global_scale;
        const float inv_scale =
            decoded_scale > 0.0f ? (1.0f / decoded_scale) : 0.0f;
        const uint8_t b0 = qp_fp4_pack_e2m1x2(xf[0] * inv_scale,
                                              xf[1] * inv_scale);
        const uint8_t b1 = qp_fp4_pack_e2m1x2(xf[2] * inv_scale,
                                              xf[3] * inv_scale);
        const uint16_t out2 =
            static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
        *reinterpret_cast<uint16_t*>(row_codes + (g << 3) + lane4 * 2u) =
            out2;
    }
#else
    (void)input; (void)codes; (void)scales; (void)row_globals;
    (void)rows; (void)cols;
#endif
}

/* ---- W4A8 prequantized activation path --------------------------------- */
__device__ __forceinline__ uint32_t w4_cp_shared_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void w4_cp_async_16(void* dst, const void* src,
                                               bool valid, const void* safe) {
    const uint32_t d = w4_cp_shared_addr(dst);
    const void* p = valid ? src : safe;
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(d), "l"(p), "r"(n)
                 : "memory");
}
__device__ __forceinline__ void w4_cp_async_8(void* dst, const void* src,
                                              bool valid, const void* safe) {
    const uint32_t d = w4_cp_shared_addr(dst);
    const void* p = valid ? src : safe;
    const int n = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(d), "l"(p), "r"(n)
                 : "memory");
}
__device__ __forceinline__ void w4_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void w4_cp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

/* Coalesced BF16 -> symmetric INT8 group-32 quantizer matching the W4A8
 * producer quantization exactly (8 threads per 32-value group, 4 values
 * per thread). Produces codes [rows, cols] and float scales [rows, k/32]. */
__global__ __launch_bounds__(256, 4) void qp_w4_quantize_bf16_kernel(
    const __nv_bfloat16* __restrict__ input, int8_t* __restrict__ codes,
    float* __restrict__ scales, uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned sub = tid & 7u;
    const uint32_t groups = cols >> 5;
    const __nv_bfloat16* src = input + static_cast<size_t>(row) * cols;
    uint8_t* row_codes =
        reinterpret_cast<uint8_t*>(codes) + static_cast<size_t>(row) * cols;
    float* row_scales = scales + static_cast<size_t>(row) * groups;
    for (uint32_t gbase = 0; gbase < groups; gbase += 32u) {
        const uint32_t g = gbase + (tid >> 3);
        const bool active = g < groups;
        float xf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float maxabs = 0.0f;
        if (active) {
            const uint2 raw = *reinterpret_cast<const uint2*>(
                src + (g << 5) + sub * 4u);
            alignas(8) __nv_bfloat16 vals[4];
            memcpy(vals, &raw, 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xf[i] = __bfloat162float(vals[i]);
                maxabs = fmaxf(maxabs, fabsf(xf[i]));
            }
        }
        maxabs = fmaxf(maxabs, __shfl_xor_sync(0xFFFFFFFFu, maxabs, 1, 8));
        maxabs = fmaxf(maxabs, __shfl_xor_sync(0xFFFFFFFFu, maxabs, 2, 8));
        maxabs = fmaxf(maxabs, __shfl_xor_sync(0xFFFFFFFFu, maxabs, 4, 8));
        if (active) {
            const float scale = maxabs * (1.0f / 127.0f);
            const float inv =
                maxabs > 0.0f ? __fdividef(127.0f, maxabs) : 0.0f;
            const uint32_t packed =
                pack_int8_pair(xf[0] * inv, xf[1] * inv) |
                (pack_int8_pair(xf[2] * inv, xf[3] * inv) << 16);
            *reinterpret_cast<uint32_t*>(row_codes + (g << 5) + sub * 4u) =
                packed;
            if (sub == 0u) {
                row_scales[g] = scale;
            }
        }
    }
}

/* W4A8 prefill GEMM consuming prequantized INT8 activation codes/scales.
 * Producer warps only decode INT8 W4 weights; consumer warps are identical
 * to the on-the-fly W4A8 kernel so accumulation order is preserved. */
__global__ __launch_bounds__(512, 1) void
gemm_quant_w4_int8_pipe_prequant_kernel(
    const uint8_t* __restrict__ a_q,
    const float* __restrict__ a_scales_q, WeightDesc weight,
    __nv_bfloat16* __restrict__ out, uint64_t m, uint64_t n, uint64_t k,
    int m_tiles, int n_tiles) {
#if __CUDA_ARCH__ >= 900
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int Stride = BK + 16;
    constexpr int GROUPS = 2;
    __shared__ __align__(16) uint8_t s_a_storage[2][BM][Stride];
    __shared__ __align__(16) uint8_t s_w_storage[2][BN][Stride];
    __shared__ __align__(8) float s_wscale_storage[2][GROUPS][BN];
    __shared__ __align__(16) float s_xscale_storage[2][BM][GROUPS];
    uint8_t* s_a = &s_a_storage[0][0][0];
    uint8_t* s_w = &s_w_storage[0][0][0];
    float* s_wscale = &s_wscale_storage[0][0][0];
    float* s_xscale = &s_xscale_storage[0][0][0];
    const unsigned tid = threadIdx.x;
    const int bid = (int)blockIdx.x;
    const int n_tile = (n_tiles > 0) ? (bid % n_tiles) : 0;
    const int m_tile = (n_tiles > 0) ? (bid / n_tiles) : 0;
    const uint64_t m0 = (uint64_t)m_tile * BM;
    const uint64_t n0 = (uint64_t)n_tile * BN;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const uint32_t num_stages = (uint32_t)(groups / GROUPS);
    const bool producer = tid < 256u;
    const unsigned lane = tid & 31u;
    const uint8_t* qdata = weight.qdata;
    const uint16_t* scales = weight.scales;

    auto load_stage = [&](uint32_t stage, int buf) {
        const uint64_t k0 = (uint64_t)stage * BK;
        const uint32_t g = stage * GROUPS;
        uint8_t* sa = s_a + (size_t)buf * BM * Stride;
        uint8_t* sw = s_w + (size_t)buf * BN * Stride;
        float* swsc = s_wscale + (size_t)buf * GROUPS * BN;
        float* sx = s_xscale + (size_t)buf * BM * GROUPS;
        const unsigned row = tid >> 1;
        const unsigned seg = tid & 1u;
        const uint64_t gm = m0 + row;
        {
            const bool valid = gm < m;
            const uint64_t aoff =
                static_cast<size_t>(gm) * k + k0 +
                static_cast<uint64_t>(seg) * 32u;
            uint8_t* dst =
                sa + static_cast<size_t>(row) * Stride + seg * 32u;
            w4_cp_async_16(dst, a_q + aoff, valid, a_q);
            w4_cp_async_16(dst + 16u, a_q + aoff + 16u, valid, a_q);
        }
        if (seg == 0u) {
            const bool valid = gm < m && (g + GROUPS <= groups);
            w4_cp_async_8(sx + static_cast<size_t>(row) * GROUPS,
                          a_scales_q + static_cast<size_t>(gm) * groups + g,
                          valid, a_scales_q);
        }
        const uint64_t nr = n0 + row;
#pragma unroll
        for (int gi = 0; gi < GROUPS; ++gi) {
            uint2 wr = make_uint2(0u, 0u);
            if (nr < n) {
                const uint8_t* src = qdata + nr * row_bytes + (k0 >> 1) +
                                     gi * 16 + seg * 8;
                wr = *reinterpret_cast<const uint2*>(src);
            }
            const uint32_t w0 = wr.x;
            const uint32_t w1 = wr.y;
            uint32_t o0, o1, o2, o3;
            o0 = nibble_pair_arith(w0 & 0xFFu) |
                 (nibble_pair_arith((w0 >> 8) & 0xFFu) << 16);
            o1 = nibble_pair_arith((w0 >> 16) & 0xFFu) |
                 (nibble_pair_arith(w0 >> 24) << 16);
            o2 = nibble_pair_arith(w1 & 0xFFu) |
                 (nibble_pair_arith((w1 >> 8) & 0xFFu) << 16);
            o3 = nibble_pair_arith((w1 >> 16) & 0xFFu) |
                 (nibble_pair_arith(w1 >> 24) << 16);
            *reinterpret_cast<uint4*>(sw +
                                      static_cast<size_t>(row) * Stride +
                                      gi * 32 + seg * 16) =
                make_uint4(o0, o1, o2, o3);
        }
        swsc[seg * BN + row] =
            nr < n ? f16_bits_to_f32(scales[nr * groups + g + seg]) : 0.0f;
    };

    auto cta_sync = []() { asm volatile("bar.sync 0;" ::: "memory"); };
    if (producer) {
        load_stage(0, 0);
        w4_cp_commit();
        w4_cp_wait_all();
        cta_sync();
        for (uint32_t stage = 0; stage < num_stages; ++stage) {
            if (stage + 1 < num_stages) {
                load_stage(stage + 1, (int)((stage + 1) & 1u));
                w4_cp_commit();
                w4_cp_wait_all();
            }
            cta_sync();
        }
    } else {
        cta_sync();
        float acc[2][8][4] = {};
        const unsigned ctid = tid - 256u;
        const unsigned warp = ctid >> 5;
        const unsigned group = lane >> 2;
        const unsigned pair = lane & 3u;
        const unsigned warp_m = warp >> 1;
        const unsigned warp_n = warp & 1u;
        const int cols_base = (int)warp_n * 64;
        for (uint32_t stage = 0; stage < num_stages; ++stage) {
            const int cur = (int)(stage & 1u);
            const uint8_t* sa = s_a + (size_t)cur * BM * Stride;
            const uint8_t* sw = s_w + (size_t)cur * BN * Stride;
            const float* swsc = s_wscale + (size_t)cur * GROUPS * BN;
            const float* sx = s_xscale + (size_t)cur * BM * GROUPS;
            const unsigned arow_base = warp_m * 32;
#pragma unroll
            for (int gi = 0; gi < GROUPS; ++gi) {
                const int koff = gi * 32;
                uint32_t af[2][4];
#pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    const unsigned r0 = arow_base + ms * 16 + group;
                    const unsigned r1 = r0 + 8;
                    af[ms][0] = *reinterpret_cast<const uint32_t*>(
                        sa + r0 * Stride + koff + pair * 4);
                    af[ms][1] = *reinterpret_cast<const uint32_t*>(
                        sa + r1 * Stride + koff + pair * 4);
                    af[ms][2] = *reinterpret_cast<const uint32_t*>(
                        sa + r0 * Stride + koff + pair * 4 + 16);
                    af[ms][3] = *reinterpret_cast<const uint32_t*>(
                        sa + r1 * Stride + koff + pair * 4 + 16);
                }
                const float x00 = sx[(arow_base + group) * GROUPS + gi];
                const float x01 = sx[(arow_base + group + 8) * GROUPS + gi];
                const float x10 = sx[(arow_base + 16 + group) * GROUPS + gi];
                const float x11 =
                    sx[(arow_base + 16 + group + 8) * GROUPS + gi];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = cols_base + nt * 8 + (int)group;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                        sw + col * Stride + koff + pair * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                        sw + col * Stride + koff + pair * 4 + 16);
                    const int ocol = cols_base + nt * 8 + 2 * (int)pair;
                    const float2 wsl =
                        *reinterpret_cast<const float2*>(&swsc[gi * BN + ocol]);
                    const float ws0 = wsl.x;
                    const float ws1 = wsl.y;
                    int32_t di[4];
                    mma_int8_m16n8k32(di, af[0][0], af[0][1], af[0][2],
                                      af[0][3], b0, b1);
                    acc[0][nt][0] =
                        fmaf(__int2float_rn(di[0]), ws0 * x00, acc[0][nt][0]);
                    acc[0][nt][1] =
                        fmaf(__int2float_rn(di[1]), ws1 * x00, acc[0][nt][1]);
                    acc[0][nt][2] =
                        fmaf(__int2float_rn(di[2]), ws0 * x01, acc[0][nt][2]);
                    acc[0][nt][3] =
                        fmaf(__int2float_rn(di[3]), ws1 * x01, acc[0][nt][3]);
                    mma_int8_m16n8k32(di, af[1][0], af[1][1], af[1][2],
                                      af[1][3], b0, b1);
                    acc[1][nt][0] =
                        fmaf(__int2float_rn(di[0]), ws0 * x10, acc[1][nt][0]);
                    acc[1][nt][1] =
                        fmaf(__int2float_rn(di[1]), ws1 * x10, acc[1][nt][1]);
                    acc[1][nt][2] =
                        fmaf(__int2float_rn(di[2]), ws0 * x11, acc[1][nt][2]);
                    acc[1][nt][3] =
                        fmaf(__int2float_rn(di[3]), ws1 * x11, acc[1][nt][3]);
                }
            }
            cta_sync();
        }
#pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const uint64_t r0 = m0 + warp_m * 32 + ms * 16 + group;
            const uint64_t r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint64_t c0 = n0 + cols_base + nt * 8 + 2 * pair;
                if (r0 < m) {
                    if (c0 < n)
                        out[r0 * n + c0] = __float2bfloat16_rn(acc[ms][nt][0]);
                    if (c0 + 1 < n)
                        out[r0 * n + c0 + 1] =
                            __float2bfloat16_rn(acc[ms][nt][1]);
                }
                if (r1 < m) {
                    if (c0 < n)
                        out[r1 * n + c0] = __float2bfloat16_rn(acc[ms][nt][2]);
                    if (c0 + 1 < n)
                        out[r1 * n + c0 + 1] =
                            __float2bfloat16_rn(acc[ms][nt][3]);
                }
            }
        }
    }
#else
    (void)a_q; (void)a_scales_q; (void)weight; (void)out;
    (void)m; (void)n; (void)k; (void)m_tiles; (void)n_tiles;
#endif
}

}  // namespace

KestrelStatus launch_gemm_quantized_gemv_post(
    const WeightDesc& weight, const void* a, void* c, uint32_t dtype,
    uint64_t n, uint64_t k, int epilogue, float divisor,
    cudaStream_t stream) {
    if (n == 0) {
        return KESTREL_OK;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gemm_quantized_typed<float>(
                weight, a, c, nullptr, 0, 1, n, k, 1.0f, 0.0f, stream,
                epilogue, divisor);
        case KESTREL_DTYPE_F16:
            return launch_gemm_quantized_typed<__half>(
                weight, a, c, nullptr, 0, 1, n, k, 1.0f, 0.0f, stream,
                epilogue, divisor);
        case KESTREL_DTYPE_BF16:
            return launch_gemm_quantized_typed<__nv_bfloat16>(
                weight, a, c, nullptr, 0, 1, n, k, 1.0f, 0.0f, stream,
                epilogue, divisor);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}



KestrelStatus launch_w4_quantize_dense_bf16(
    const void* input, void* codes, void* scales, uint64_t rows, uint64_t cols,
    cudaStream_t stream) {
    if (!w4_int8_mma_supported()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (rows == 0 || cols == 0) {
        return KESTREL_OK;
    }
    if (input == nullptr || codes == nullptr || scales == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((cols % 64u) != 0 || rows > 0x7FFFFFFFull || cols > 0x7FFFFFFFull ||
        (reinterpret_cast<uintptr_t>(input) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(codes) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(scales) & 3u) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const dim3 grid(static_cast<unsigned>(rows));
    qp_w4_quantize_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<int8_t*>(codes), static_cast<float*>(scales),
        static_cast<uint32_t>(rows), static_cast<uint32_t>(cols));
    return check_kernel_launch();
}

KestrelStatus launch_w4_gemm_prequant_bf16(
    const void* a_codes, const void* a_scales, WeightDesc weight, void* out,
    uint64_t m, uint64_t n, uint64_t k, cudaStream_t stream) {
    if (!w4_int8_mma_supported()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (m == 0 || n == 0) {
        return KESTREL_OK;
    }
    if (a_codes == nullptr || a_scales == nullptr || out == nullptr ||
        weight.kind != KESTREL_QUANT_BLOCK_SCALED || weight.qdata == nullptr ||
        weight.scales == nullptr || (k % 64u) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t m_tiles = (m + 127u) / 128u;
    const uint64_t n_tiles = (n + 127u) / 128u;
    if (m_tiles == 0 || n_tiles == 0 || m_tiles > 0x7FFFFFFFull / 8u ||
        n_tiles > 0x7FFFFFFFull || m_tiles * n_tiles > 0x7FFFFFFFull) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const unsigned blocks = static_cast<unsigned>(m_tiles * n_tiles);
    gemm_quant_w4_int8_pipe_prequant_kernel<<<blocks, 512, 0, stream>>>(
        static_cast<const uint8_t*>(a_codes),
        static_cast<const float*>(a_scales), weight,
        static_cast<__nv_bfloat16*>(out), m, n, k,
        static_cast<int>(m_tiles), static_cast<int>(n_tiles));
    return check_kernel_launch();
}

KestrelStatus launch_nvfp4_quantize_dense_bf16(
    const void* input, void* codes, void* scales, float* row_globals,
    uint64_t rows, uint64_t cols, cudaStream_t stream) {
    if (!fp4_mma_available()) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (rows == 0 || cols == 0) {
        return KESTREL_OK;
    }
    if (input == nullptr || codes == nullptr || scales == nullptr ||
        row_globals == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((cols % 128u) != 0 || rows > 0x7FFFFFFFull ||
        cols > 0x7FFFFFFFull ||
        (reinterpret_cast<uintptr_t>(input) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(codes) & 1u) != 0 ||
        (reinterpret_cast<uintptr_t>(row_globals) & 3u) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const dim3 grid(static_cast<unsigned>(rows));
    qp_nvfp4_quantize_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<uint8_t*>(codes), static_cast<uint8_t*>(scales),
        row_globals, static_cast<uint32_t>(rows),
        static_cast<uint32_t>(cols));
    return check_kernel_launch();
}

KestrelStatus launch_nvfp4_dense_gemm_128(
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
    if (out == nullptr || a_codes == nullptr || a_scales == nullptr ||
        a_row_global_scales == nullptr || weight.kind != KESTREL_QUANT_NVFP4 ||
        weight.qdata == nullptr || weight.scales == nullptr ||
        (k % kQpFp4BlockK) != 0 ||
        !std::isfinite(weight.global_scale) || weight.global_scale <= 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (m > 0xFFFFFF80ull || n > 0xFFFFFF80ull || k > 0xFFFFFF80ull) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t n_tiles = (n + kQpFp4BlockN - 1) / kQpFp4BlockN;
    const uint64_t m_tiles = (m + kQpFp4BlockM - 1) / kQpFp4BlockM;
    if (n_tiles == 0 || n_tiles > 0x7FFFFFFFu || m_tiles > 65535u) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const dim3 grid(static_cast<unsigned>(n_tiles),
                    static_cast<unsigned>(m_tiles));
    const auto* codes = static_cast<const uint8_t*>(a_codes);
    const auto* scales = static_cast<const uint8_t*>(a_scales);
    switch (out_dtype) {
        case KESTREL_DTYPE_F32:
            qp_fp4_gemm_128_kernel<float><<<grid, 256, 0, stream>>>(
                codes, scales, a_row_global_scales, weight,
                static_cast<float*>(out), m, n, k);
            break;
        case KESTREL_DTYPE_F16:
            qp_fp4_gemm_128_kernel<__half><<<grid, 256, 0, stream>>>(
                codes, scales, a_row_global_scales, weight,
                static_cast<__half*>(out), m, n, k);
            break;
        case KESTREL_DTYPE_BF16:
            qp_fp4_gemm_128_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                codes, scales, a_row_global_scales, weight,
                static_cast<__nv_bfloat16*>(out), m, n, k);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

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
                if (weight.kind == KESTREL_QUANT_NVFP4 && m >= 1 &&
                    m <= 65535u * 16u && n % 16 == 0 && n / 16 <= 0x7fffffffu &&
                    k >= 512 && k % 64 == 0 && !has_bias && alpha == 1.0f &&
                    beta == 0.0f && reinterpret_cast<uintptr_t>(a) % alignof(uint4) == 0 &&
                    reinterpret_cast<uintptr_t>(weight.qdata) % alignof(uint2) == 0) {
                    // Wide tiles halve weight decoding, but a short K or a narrow
                    // output grid cannot amortize the extra registers and reduction.
                    const bool wide = m % 32 == 0 && n >= 4096 && k >= 4096;
                    const unsigned rows = wide ? 32 : 16;
                    const auto* input = static_cast<const __nv_bfloat16*>(a);
                    auto* output = static_cast<__nv_bfloat16*>(c);
                    const bool use_pdl =
                        pdl_should_overlap(stream, m, n, k, a, c,
                                           weight.qdata, weight.scales);
                    if (m <= 8) {
                        const dim3 grid(static_cast<unsigned>(n / 16), 1);
                        if (k == 512) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_small_k_kernel<512>, input,
                                weight, output, m, n));
                        }
                        if (k == 2048) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_small_k_kernel<2048>, input,
                                weight, output, m, n));
                        }
                        if (k == 4096) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_small_k_kernel<4096>, input,
                                weight, output, m, n));
                        }
                        if (k == 6144) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_small_k_kernel<6144>, input,
                                weight, output, m, n));
                        }
                        if (k == 10240) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_small_k_kernel<10240>, input,
                                weight, output, m, n));
                        }
                        return pdl_launch_status(pdl_launch_kernel(
                            use_pdl, grid, dim3(256), 0, stream,
                            gemm_quant_nvfp4_mma_small_kernel<8>, input,
                            weight, output, m, n, k));
                    } else if (!wide && m <= 16 && n < 1024) {
                        // Narrow output grids benefit more from splitting the
                        // token tiles across blocks than from sharing weights.
                        const dim3 grid(static_cast<unsigned>(n / 16),
                                        static_cast<unsigned>((m + 7) / 8));
                        return pdl_launch_status(pdl_launch_kernel(
                            use_pdl, grid, dim3(256), 0, stream, nvfp4_mma<1>,
                            input, weight, output, m, n, k));
                    } else if (!wide && m <= 16) {
                        // Row-tile m=9..16 decode batches to amortize activation
                        // loads across channel tiles (requires a full grid).
                        const int row_tiles = (n >= 4096) ? 4 : (n >= 2048 ? 2 : 1);
                        const unsigned grid_x =
                            static_cast<unsigned>((n + 16 * row_tiles - 1) /
                                                  (16 * row_tiles));
                        const unsigned grid_y =
                            static_cast<unsigned>((m + 15) / 16);
                        const dim3 grid(grid_x, grid_y);
                        if (row_tiles == 4) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_rows_kernel<2, 4>, input,
                                weight, output, m, n, k));
                        } else if (row_tiles == 2) {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_rows_kernel<2, 2>, input,
                                weight, output, m, n, k));
                        } else {
                            return pdl_launch_status(pdl_launch_kernel(
                                use_pdl, grid, dim3(256), 0, stream,
                                gemm_quant_nvfp4_mma_rows_kernel<2, 1>, input,
                                weight, output, m, n, k));
                        }
                    } else if (wide) {
                        const dim3 grid(static_cast<unsigned>(n / 16),
                                        static_cast<unsigned>((m + rows - 1) / rows));
                        return pdl_launch_status(pdl_launch_kernel(
                            use_pdl, grid, dim3(256), 0, stream, nvfp4_mma<4>,
                            input, weight, output, m, n, k));
                    } else {
                        const dim3 grid(static_cast<unsigned>(n / 16),
                                        static_cast<unsigned>((m + rows - 1) / rows));
                        return pdl_launch_status(pdl_launch_kernel(
                            use_pdl, grid, dim3(256), 0, stream, nvfp4_mma<2>,
                            input, weight, output, m, n, k));
                    }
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
