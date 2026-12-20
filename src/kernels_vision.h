#ifndef KESTREL_NVIDIA_KERNELS_VISION_H
#define KESTREL_NVIDIA_KERNELS_VISION_H

#include "kestrel_vision_ext_v1.h"
#include "types.h"

#include <cuda_runtime_api.h>
#include <cstdint>

namespace kestrel_nvidia {

KestrelStatus launch_vision_normalize_patchify(uint32_t dtype,
                                              const uint8_t* src,
                                              void* dst,
                                              uint64_t num_patches,
                                              uint64_t patch_dim,
                                              uint64_t patch_size,
                                              uint64_t temporal_patch_size,
                                              float mean0,
                                              float mean1,
                                              float mean2,
                                              float std0,
                                              float std1,
                                              float std2,
                                              uint32_t flags,
                                              cudaStream_t stream);

KestrelStatus launch_vision_layernorm(uint32_t dtype,
                                     const void* input,
                                     const void* weight,
                                     const void* bias,
                                     void* out,
                                     uint64_t rows,
                                     uint64_t cols,
                                     float eps,
                                     cudaStream_t stream);

KestrelStatus launch_vision_gelu(uint32_t dtype,
                                const void* input,
                                void* out,
                                uint64_t count,
                                uint32_t flags,
                                cudaStream_t stream);

KestrelStatus launch_vision_rope_2d(uint32_t dtype,
                                   void* q,
                                   void* k,
                                   const float* cos_table,
                                   const float* sin_table,
                                   uint64_t tokens,
                                   uint64_t num_q_heads,
                                   uint64_t num_kv_heads,
                                   uint64_t head_dim,
                                   uint32_t flags,
                                   cudaStream_t stream);

KestrelStatus launch_vision_varlen_sdpa(uint32_t dtype,
                                       const void* q,
                                       const void* k,
                                       const void* v,
                                       void* out,
                                       const int32_t* cu_seqlens,
                                       uint64_t total_tokens,
                                       uint64_t num_seqs,
                                       uint64_t num_q_heads,
                                       uint64_t num_kv_heads,
                                       uint64_t head_dim,
                                       float softmax_scale,
                                       uint32_t flags,
                                       cudaStream_t stream);

KestrelStatus launch_vision_spatial_merge(uint32_t dtype,
                                         const void* input,
                                         void* output,
                                         const int32_t* grid_hw,
                                         const int32_t* cu_seqlens,
                                         uint64_t num_images,
                                         uint64_t total_merged,
                                         uint64_t hidden_size,
                                         uint64_t merge_size,
                                         uint32_t flags,
                                         cudaStream_t stream);

KestrelStatus launch_vision_row_gather(uint32_t dtype,
                                      const void* src,
                                      const int32_t* indices,
                                      void* dst,
                                      uint64_t out_rows,
                                      uint64_t cols,
                                      uint32_t flags,
                                      cudaStream_t stream);

KestrelStatus launch_vision_scatter_embed(uint32_t dtype,
                                         const void* src,
                                         const int32_t* positions,
                                         void* dst,
                                         uint64_t count,
                                         uint64_t tokens,
                                         uint64_t hidden_size,
                                         cudaStream_t stream);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_KERNELS_VISION_H */