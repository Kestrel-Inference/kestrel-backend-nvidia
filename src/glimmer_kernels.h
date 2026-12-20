#ifndef KESTREL_NVIDIA_GLIMMER_KERNELS_H
#define KESTREL_NVIDIA_GLIMMER_KERNELS_H

#include "types.h"

#include <cuda_runtime_api.h>
#include <cstdint>

namespace kestrel_nvidia {

/* Device-side parameters shared by the quantized attention launcher/kernel. */
struct GlimmerAttentionParams {
    const void* q;
    const uint8_t* k_cache;
    const uint8_t* v_cache;
    void* out;
    const int32_t* block_table;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    uint64_t num_tokens;
    uint64_t num_seqs;
    uint64_t max_blocks;
    uint64_t num_blocks;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint64_t block_size;
    uint64_t groups;
    uint64_t data_bytes_per_group;
    uint64_t row_bytes;
    uint32_t dtype;
    uint32_t quant_kind;
    float softmax_scale;
    int32_t sliding_window;
    int decode;
};

KestrelStatus launch_glimmer_logit_softcap(uint32_t dtype,
                                          const void* input,
                                          void* out,
                                          uint64_t count,
                                          float cap,
                                          float multiplier,
                                          cudaStream_t stream);

KestrelStatus launch_glimmer_kv_write_quant(uint32_t dtype,
                                           const void* k,
                                           const void* v,
                                           void* k_cache,
                                           void* v_cache,
                                           const void* slot_mapping,
                                           uint64_t tokens,
                                           uint32_t num_blocks,
                                           uint32_t block_size,
                                           uint32_t num_kv_heads,
                                           uint32_t head_dim,
                                           uint32_t quant_kind,
                                           cudaStream_t stream);

KestrelStatus launch_glimmer_paged_attention_quant(
    const GlimmerAttentionParams& params,
    cudaStream_t stream);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_GLIMMER_KERNELS_H */