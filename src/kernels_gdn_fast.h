#ifndef KESTREL_NVIDIA_KERNELS_GDN_FAST_H
#define KESTREL_NVIDIA_KERNELS_GDN_FAST_H

#include "kernels.h"

#include <cuda_runtime.h>

namespace kestrel_nvidia {

constexpr uint64_t kGdnFastChunkTokens = 1024;

inline bool gdn_fast_supported(uint64_t key_dim,
                               uint64_t value_dim,
                               uint64_t conv_kernel,
                               uint64_t num_v_heads) {
    if (conv_kernel != 4ull || num_v_heads == 0 ||
        num_v_heads > 0x7FFFFFFFull) {
        return false;
    }
    const bool key_ok = key_dim == 64ull || key_dim == 128ull;
    const bool value_ok = value_dim == 64ull || value_dim == 128ull;
    return key_ok && value_ok;
}

KestrelStatus launch_gdn_fast(const void* qkv,
                             const void* z,
                             const void* b,
                             const void* a,
                             const void* conv_weight,
                             const float* dt_bias,
                             const float* a_log,
                             const void* norm_weight,
                             void* out,
                             void* conv_state,
                             float* ssm_state,
                             const uint32_t* seq_slots,
                             const uint32_t* query_lens,
                             int metadata_on_device,
                             uint32_t dtype,
                             uint64_t tokens,
                             uint64_t num_k_heads,
                             uint64_t num_v_heads,
                             uint64_t key_head_dim,
                             uint64_t value_head_dim,
                             uint64_t conv_kernel,
                             uint64_t num_seqs,
                             float rms_eps,
                             float l2norm_eps,
                             int sigmoid_gate,
                             float* workspace,
                             size_t workspace_floats,
                             cudaStream_t stream);

KestrelStatus launch_gdn_fast_state_out(
    const void* qkv,
    const void* z,
    const void* b,
    const void* a,
    const void* conv_weight,
    const float* dt_bias,
    const float* a_log,
    const void* norm_weight,
    void* out,
    const void* conv_state_in,
    const float* ssm_state_in,
    void* conv_state_out,
    float* ssm_state_out,
    const uint32_t* seq_slots,
    const uint32_t* query_lens,
    int metadata_on_device,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_k_heads,
    uint64_t num_v_heads,
    uint64_t key_head_dim,
    uint64_t value_head_dim,
    uint64_t conv_kernel,
    uint64_t num_seqs,
    float rms_eps,
    float l2norm_eps,
    int sigmoid_gate,
    cudaStream_t stream);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_KERNELS_GDN_FAST_H */