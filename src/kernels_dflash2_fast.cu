#include "kernels.h"

#include "kernels_common.cuh"

#include <cstddef>
#include <cstdint>

namespace kestrel_nvidia {

namespace {

constexpr int kTableGemmColumns = 16;
constexpr int kTableGemmBlockK = 64;
constexpr int kTableGemmRows = 16;
constexpr int kTableGemmThreads = 128;

struct Dflash2TableGemmParams {
    const uint32_t* row_ids;
    WeightDesc weight;
    const void* input;
    void* out;
    uint64_t rows;
    uint64_t columns;
    uint64_t hidden;
};

/* Selected-row dense GEMM: out[m, n] = sum_k input[m, k] * table[row[n], k].
 * One block owns 16 output columns (table rows) and any M <= 16. K is walked
 * in ascending order with a single FP32 accumulator per output so the
 * accumulation order matches the dense tile kernel bit-for-bit. */
template <typename T>
__global__ __launch_bounds__(kTableGemmThreads) void dflash2_table_gemm_kernel(
    Dflash2TableGemmParams p) {
    constexpr int kCols = kTableGemmColumns;
    constexpr int kBK = kTableGemmBlockK;
    constexpr int kRows = kTableGemmRows;
    const unsigned tid = threadIdx.x;
    const uint64_t col0 = static_cast<uint64_t>(blockIdx.x) * kCols;
    const T* a = static_cast<const T*>(p.input);
    T* out = static_cast<T*>(p.out);
    __shared__ __align__(16) float w_s[kBK][kCols + 1];
    __shared__ __align__(16) float a_s[kRows][kBK + 1];
    __shared__ uint32_t s_tok[kCols];
    if (tid < static_cast<unsigned>(kCols)) {
        const uint64_t col = col0 + tid;
        s_tok[tid] = col < p.columns ? p.row_ids[col] : 0u;
    }
    __syncthreads();
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const unsigned lane_col = tid & 15u;
    const unsigned lane_row = tid >> 4;  // 0..7
    for (uint64_t k0 = 0; k0 < p.hidden; k0 += kBK) {
        const uint64_t kk_len =
            (p.hidden - k0) < static_cast<uint64_t>(kBK)
                ? (p.hidden - k0)
                : static_cast<uint64_t>(kBK);
        for (unsigned idx = tid; idx < static_cast<unsigned>(kCols * kBK);
             idx += kTableGemmThreads) {
            const unsigned c = idx >> 6;
            const unsigned kk = idx & 63u;
            float value = 0.0f;
            if (static_cast<uint64_t>(c) + col0 < p.columns &&
                static_cast<uint64_t>(kk) < kk_len) {
                value = weight_at(p.weight, s_tok[c], k0 + kk, p.hidden);
            }
            w_s[kk][c] = value;
        }
        for (unsigned idx = tid; idx < static_cast<unsigned>(kRows * kBK);
             idx += kTableGemmThreads) {
            const unsigned r = idx >> 6;
            const unsigned kk = idx & 63u;
            float value = 0.0f;
            if (static_cast<uint64_t>(r) < p.rows &&
                static_cast<uint64_t>(kk) < kk_len) {
                value = to_float(a[static_cast<uint64_t>(r) * p.hidden + k0 +
                                   kk]);
            }
            a_s[r][kk] = value;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kBK; ++kk) {
            const float wv = w_s[kk][lane_col];
            acc0 = fmaf(a_s[lane_row][kk], wv, acc0);
            acc1 = fmaf(a_s[lane_row + 8u][kk], wv, acc1);
        }
        __syncthreads();
    }
    const uint64_t col = col0 + lane_col;
    if (col < p.columns) {
        if (lane_row < p.rows) {
            store_float(out + static_cast<uint64_t>(lane_row) * p.columns + col,
                        acc0);
        }
        if (lane_row + 8u < p.rows) {
            store_float(
                out + static_cast<uint64_t>(lane_row + 8u) * p.columns + col,
                acc1);
        }
    }
}

__device__ __forceinline__ uint32_t dflash2_sortable_f32_key(float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits ^ ((bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

struct Dflash2TopkMergeParams {
    const uint32_t* base_ids;
    const float* base_values;
    const uint32_t* context_ids;
    const float* context_values;
    const uint32_t* base_tokens;
    const uint32_t* context_tokens;
    uint32_t* out_ids;
    float* out_values;
    uint64_t rows;
    uint64_t base_k;
    uint64_t context_k;
    uint64_t top_k;
};

/* One warp per row; each lane owns one candidate (base entries first, then
 * context entries). Repeated warp argmax selects descending total-order value
 * with ascending token id breaking ties, matching the host merge comparator. */
__global__ __launch_bounds__(32) void dflash2_topk_merge_kernel(
    Dflash2TopkMergeParams p) {
    const uint64_t row = blockIdx.x;
    if (row >= p.rows) {
        return;
    }
    const unsigned lane = threadIdx.x;
    bool valid = false;
    float val = 0.0f;
    uint32_t tok = 0u;
    if (static_cast<uint64_t>(lane) < p.base_k) {
        const uint64_t idx = p.base_ids[row * p.base_k + lane];
        tok = p.base_tokens[idx];
        val = p.base_values[row * p.base_k + lane];
        valid = true;
    } else if (static_cast<uint64_t>(lane) < p.base_k + p.context_k) {
        const uint64_t j = static_cast<uint64_t>(lane) - p.base_k;
        const uint64_t idx = p.context_ids[row * p.context_k + j];
        tok = p.context_tokens[idx];
        val = p.context_values[row * p.context_k + j];
        valid = true;
    }
    bool used = false;
    for (uint64_t slot = 0; slot < p.top_k; ++slot) {
        uint32_t best_key =
            (valid && !used) ? dflash2_sortable_f32_key(val) : 0u;
        uint32_t best_tok = (valid && !used) ? tok : 0xFFFFFFFFu;
        int best_ok = (valid && !used) ? 1 : 0;
        int best_lane = static_cast<int>(lane);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other_key =
                __shfl_xor_sync(0xFFFFFFFFu, best_key, offset);
            const uint32_t other_tok =
                __shfl_xor_sync(0xFFFFFFFFu, best_tok, offset);
            const int other_ok =
                __shfl_xor_sync(0xFFFFFFFFu, best_ok, offset);
            const int other_lane =
                __shfl_xor_sync(0xFFFFFFFFu, best_lane, offset);
            const bool take =
                other_ok &&
                (!best_ok || other_key > best_key ||
                 (other_key == best_key &&
                  (other_tok < best_tok ||
                   (other_tok == best_tok && other_lane < best_lane))));
            if (take) {
                best_key = other_key;
                best_tok = other_tok;
                best_ok = other_ok;
                best_lane = other_lane;
            }
        }
        const float best_val =
            __shfl_sync(0xFFFFFFFFu, val, best_lane);
        if (lane == 0 && best_ok) {
            p.out_ids[row * p.top_k + slot] = best_tok;
            p.out_values[row * p.top_k + slot] = best_val;
        }
        if (valid && static_cast<int>(lane) == best_lane) {
            used = true;
        }
    }
}

}  // namespace

KestrelStatus launch_dflash2_table_gemm(const WeightDesc& weight,
                                       const uint32_t* row_ids,
                                       const void* input,
                                       void* out,
                                       uint32_t dtype,
                                       uint64_t rows,
                                       uint64_t columns,
                                       uint64_t hidden,
                                       cudaStream_t stream) {
    if (rows == 0 || columns == 0 || hidden == 0) {
        return KESTREL_OK;
    }
    Dflash2TableGemmParams p{};
    p.row_ids = row_ids;
    p.weight = weight;
    p.input = input;
    p.out = out;
    p.rows = rows;
    p.columns = columns;
    p.hidden = hidden;
    const unsigned blocks =
        static_cast<unsigned>((columns + (kTableGemmColumns - 1)) /
                              kTableGemmColumns);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            dflash2_table_gemm_kernel<float>
                <<<blocks, kTableGemmThreads, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            dflash2_table_gemm_kernel<__half>
                <<<blocks, kTableGemmThreads, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            dflash2_table_gemm_kernel<__nv_bfloat16>
                <<<blocks, kTableGemmThreads, 0, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_dflash2_topk_merge(const uint32_t* base_ids,
                                       const float* base_values,
                                       const uint32_t* context_ids,
                                       const float* context_values,
                                       const uint32_t* base_tokens,
                                       const uint32_t* context_tokens,
                                       uint32_t* out_ids,
                                       float* out_values,
                                       uint64_t rows,
                                       uint64_t base_k,
                                       uint64_t context_k,
                                       uint64_t top_k,
                                       cudaStream_t stream) {
    if (rows == 0 || top_k == 0) {
        return KESTREL_OK;
    }
    Dflash2TopkMergeParams p{};
    p.base_ids = base_ids;
    p.base_values = base_values;
    p.context_ids = context_ids;
    p.context_values = context_values;
    p.base_tokens = base_tokens;
    p.context_tokens = context_tokens;
    p.out_ids = out_ids;
    p.out_values = out_values;
    p.rows = rows;
    p.base_k = base_k;
    p.context_k = context_k;
    p.top_k = top_k;
    const unsigned blocks = static_cast<unsigned>(rows);
    dflash2_topk_merge_kernel<<<blocks, 32, 0, stream>>>(p);
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia