#ifndef KESTREL_NVIDIA_KERNELS_QUANT_H
#define KESTREL_NVIDIA_KERNELS_QUANT_H

#include "types.h"

#include <cstdint>

namespace kestrel_nvidia {

/* Larger-M NVFP4 dense prefill GEMM for BF16/F16/F32 outputs. Consumes the
 * activation code/scale/global buffers produced by
 * launch_fp4_quantize_activations and a canonical NVFP4 WeightDesc, matching
 * launch_fp4_gemm semantics while using a 128x128 block tile with ldmatrix
 * operand loads, 32-bit indexing, and a shared-staged coalesced BF16
 * epilogue. Returns KESTREL_ERR_UNSUPPORTED when the architecture-specific
 * block-scaled MMA path is unavailable. */
/* W4A8 coalesced activation quantizer and prequantized-W4 GEMM for the
 * group-32 block-scaled prefill path. Returns KESTREL_ERR_UNSUPPORTED when
 * the INT8 MMA path is unavailable or geometry/alignment is unsupported so
 * callers can fall back to launch_gemm_quantized. */
KestrelStatus launch_w4_quantize_dense_bf16(const void* input, void* codes,
                                            void* scales, uint64_t rows,
                                            uint64_t cols, cudaStream_t stream);
KestrelStatus launch_w4_gemm_prequant_bf16(const void* a_codes,
                                           const void* a_scales, WeightDesc weight,
                                           void* out, uint64_t m, uint64_t n,
                                           uint64_t k, cudaStream_t stream);

/* Vectorized/coalesced BF16 NVFP4 activation quantizer for the dense prefill
 * path. Produces the same codes/scales/row-global layout as
 * launch_fp4_quantize_activations. Returns KESTREL_ERR_UNSUPPORTED when the
 * FP4 conversion path is unavailable or the geometry/alignment is outside the
 * fast path (callers should fall back to launch_fp4_quantize_activations). */
KestrelStatus launch_nvfp4_quantize_dense_bf16(const void* input, void* codes,
                                               void* scales,
                                               float* row_globals, uint64_t rows,
                                               uint64_t cols,
                                               cudaStream_t stream);

KestrelStatus launch_nvfp4_dense_gemm_128(const void* a_codes,
                                          const void* a_scales,
                                          const float* a_row_global_scales,
                                          WeightDesc weight,
                                          void* out,
                                          uint32_t out_dtype,
                                          uint64_t m,
                                          uint64_t n,
                                          uint64_t k,
                                          cudaStream_t stream);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_KERNELS_QUANT_H */