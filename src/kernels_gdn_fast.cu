#include "kernels_gdn_fast.h"

#include "kernels_common.cuh"

namespace kestrel_nvidia {

namespace {

__device__ __forceinline__ float gdn_fast_sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ __forceinline__ float gdn_fast_silu(float value) {
    return value / (1.0f + expf(-value));
}

__device__ __forceinline__ float gdn_fast_softplus(float value) {
    const float magnitude = fabsf(value);
    return fmaxf(value, 0.0f) + log1pf(expf(-magnitude));
}

__device__ __forceinline__ void gdn_fast_resolve_meta(
    const SeqLaunchMetadata& meta, uint64_t* shared, unsigned tid) {
    if (tid == 0u) {
        uint64_t token_offset = 0;
        uint64_t seq_len = 0;
        uint64_t slot = 0;
        resolve_seq_launch_metadata(meta, &token_offset, &seq_len, &slot);
        shared[0] = token_offset;
        shared[1] = seq_len;
        shared[2] = slot;
    }
    __syncthreads();
}

template <typename T, int KDim, int VDim>
__global__ void gdn_fused_fast_kernel(const T* __restrict__ qkv,
                                      const T* __restrict__ z,
                                      const T* __restrict__ b,
                                      const T* __restrict__ a,
                                      const T* __restrict__ conv_weight,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ a_log,
                                      const T* __restrict__ norm_weight,
                                      const T* __restrict__ conv_state_ro,
                                      float* __restrict__ ssm_state,
                                      T* __restrict__ out,
                                      SeqLaunchMetadata meta,
                                      uint64_t num_k_heads,
                                      uint64_t num_v_heads,
                                      float rms_eps,
                                      float l2norm_eps,
                                      int sigmoid_gate) {
    constexpr int kKGroups = KDim / 32;
    constexpr int kKWarps = KDim / 32;
    constexpr int kVWarps = VDim / 32;
    static_assert(KDim == 64 || KDim == 128,
                  "gdn fast requires key dim 64 or 128");
    static_assert(VDim == 64 || VDim == 128,
                  "gdn fast requires value dim 64 or 128");
    static_assert(kKGroups * VDim <= 1024, "gdn fast block exceeds 1024");

    __shared__ float s_q[KDim];
    __shared__ float s_k[KDim];
    __shared__ float s_v[VDim];
    __shared__ float s_reduce_kv[kKGroups][VDim];
    __shared__ float s_reduce_o[kKGroups][VDim];
    __shared__ float s_q_warp[kKWarps];
    __shared__ float s_k_warp[kKWarps];
    __shared__ float s_o_warp[kVWarps];
    __shared__ float s_scalars[4];
    __shared__ uint64_t s_meta[3];

    const uint64_t v_head = static_cast<uint64_t>(blockIdx.x);
    if (v_head >= num_v_heads) {
        return;
    }
    gdn_fast_resolve_meta(meta, s_meta, threadIdx.x);
    const uint64_t token_offset = s_meta[0];
    const uint64_t seq_len = s_meta[1];
    const uint64_t slot = s_meta[2];
    if (seq_len == 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int k_group = tid / VDim;
    const int v_col = tid - k_group * VDim;
    const int k_base = k_group * 32;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const uint64_t gqa_ratio = num_v_heads / num_k_heads;
    const uint64_t k_head = v_head / gqa_ratio;
    const uint64_t q_dim =
        num_k_heads * static_cast<uint64_t>(KDim);
    const uint64_t v_total =
        num_v_heads * static_cast<uint64_t>(VDim);
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const uint64_t q_ch_base = k_head * static_cast<uint64_t>(KDim);
    const uint64_t k_ch_base = q_dim + q_ch_base;
    const uint64_t v_ch_base =
        2ull * q_dim + v_head * static_cast<uint64_t>(VDim);
    const float inv_sqrt_k =
        (KDim == 64) ? 0.125f : 0.08838834764831844f;
    const float inv_v_dim = 1.0f / static_cast<float>(VDim);

    float q_w0 = 0.0f, q_w1 = 0.0f, q_w2 = 0.0f, q_w3 = 0.0f;
    float q_h0 = 0.0f, q_h1 = 0.0f, q_h2 = 0.0f;
    float k_w0 = 0.0f, k_w1 = 0.0f, k_w2 = 0.0f, k_w3 = 0.0f;
    float k_h0 = 0.0f, k_h1 = 0.0f, k_h2 = 0.0f;
    float v_w0 = 0.0f, v_w1 = 0.0f, v_w2 = 0.0f, v_w3 = 0.0f;
    float v_h0 = 0.0f, v_h1 = 0.0f, v_h2 = 0.0f;
    float norm_w = 0.0f;
    if (tid < KDim) {
        const uint64_t q_ch = q_ch_base + static_cast<uint64_t>(tid);
        const uint64_t k_ch = k_ch_base + static_cast<uint64_t>(tid);
        q_w0 = to_float(conv_weight[q_ch * 4ull + 0ull]);
        q_w1 = to_float(conv_weight[q_ch * 4ull + 1ull]);
        q_w2 = to_float(conv_weight[q_ch * 4ull + 2ull]);
        q_w3 = to_float(conv_weight[q_ch * 4ull + 3ull]);
        const uint64_t q_hist = (slot * conv_dim + q_ch) * 3ull;
        q_h0 = to_float(conv_state_ro[q_hist + 0ull]);
        q_h1 = to_float(conv_state_ro[q_hist + 1ull]);
        q_h2 = to_float(conv_state_ro[q_hist + 2ull]);
        k_w0 = to_float(conv_weight[k_ch * 4ull + 0ull]);
        k_w1 = to_float(conv_weight[k_ch * 4ull + 1ull]);
        k_w2 = to_float(conv_weight[k_ch * 4ull + 2ull]);
        k_w3 = to_float(conv_weight[k_ch * 4ull + 3ull]);
        const uint64_t k_hist = (slot * conv_dim + k_ch) * 3ull;
        k_h0 = to_float(conv_state_ro[k_hist + 0ull]);
        k_h1 = to_float(conv_state_ro[k_hist + 1ull]);
        k_h2 = to_float(conv_state_ro[k_hist + 2ull]);
    }
    if (tid < VDim) {
        const uint64_t v_ch = v_ch_base + static_cast<uint64_t>(tid);
        v_w0 = to_float(conv_weight[v_ch * 4ull + 0ull]);
        v_w1 = to_float(conv_weight[v_ch * 4ull + 1ull]);
        v_w2 = to_float(conv_weight[v_ch * 4ull + 2ull]);
        v_w3 = to_float(conv_weight[v_ch * 4ull + 3ull]);
        const uint64_t v_hist = (slot * conv_dim + v_ch) * 3ull;
        v_h0 = to_float(conv_state_ro[v_hist + 0ull]);
        v_h1 = to_float(conv_state_ro[v_hist + 1ull]);
        v_h2 = to_float(conv_state_ro[v_hist + 2ull]);
        norm_w = to_float(norm_weight[tid]);
    }
    float neg_exp_a = 0.0f;
    float dt_b = 0.0f;
    if (tid == 0) {
        neg_exp_a = -expf(a_log[v_head]);
        dt_b = dt_bias[v_head];
    }

    const uint64_t state_head_off =
        (slot * num_v_heads + v_head) *
        static_cast<uint64_t>(KDim) * static_cast<uint64_t>(VDim);
    const uint64_t state_col = static_cast<uint64_t>(v_col);
    float st[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        st[r] = __ldg(
            ssm_state + state_head_off +
            static_cast<uint64_t>(k_base + r) * VDim + state_col);
    }

    for (uint64_t pos = 0; pos < seq_len; ++pos) {
        const uint64_t token = token_offset + pos;
        float q_act = 0.0f;
        float k_act = 0.0f;
        if (tid < KDim) {
            const uint64_t q_index =
                token * conv_dim + q_ch_base + static_cast<uint64_t>(tid);
            const float raw_q = to_float(qkv[q_index]);
            const float conv_q = fmaf(
                q_h0, q_w0, fmaf(q_h1, q_w1, fmaf(q_h2, q_w2, raw_q * q_w3)));
            q_h0 = q_h1;
            q_h1 = q_h2;
            q_h2 = raw_q;
            q_act = gdn_fast_silu(conv_q);

            const uint64_t k_index =
                token * conv_dim + k_ch_base + static_cast<uint64_t>(tid);
            const float raw_k = to_float(qkv[k_index]);
            const float conv_k = fmaf(
                k_h0, k_w0, fmaf(k_h1, k_w1, fmaf(k_h2, k_w2, raw_k * k_w3)));
            k_h0 = k_h1;
            k_h1 = k_h2;
            k_h2 = raw_k;
            k_act = gdn_fast_silu(conv_k);

            float q_sq = q_act * q_act;
            float k_sq = k_act * k_act;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                q_sq += __shfl_down_sync(0xFFFFFFFFu, q_sq, mask);
                k_sq += __shfl_down_sync(0xFFFFFFFFu, k_sq, mask);
            }
            if (lane == 0) {
                s_q_warp[warp] = q_sq;
                s_k_warp[warp] = k_sq;
            }
        }
        if (tid < VDim) {
            const uint64_t v_index =
                token * conv_dim + v_ch_base + static_cast<uint64_t>(tid);
            const float raw_v = to_float(qkv[v_index]);
            const float conv_v = fmaf(
                v_h0, v_w0, fmaf(v_h1, v_w1, fmaf(v_h2, v_w2, raw_v * v_w3)));
            v_h0 = v_h1;
            v_h1 = v_h2;
            v_h2 = raw_v;
            s_v[tid] = gdn_fast_silu(conv_v);
        }
        if (tid == 0) {
            const uint64_t scalar_index = token * num_v_heads + v_head;
            const float a_value = to_float(a[scalar_index]);
            const float b_value = to_float(b[scalar_index]);
            const float softplus = gdn_fast_softplus(a_value + dt_b);
            s_scalars[2] = expf(neg_exp_a * softplus);
            s_scalars[3] = gdn_fast_sigmoid(b_value);
        }
        __syncthreads();

        if (tid < KDim) {
            float q_sum = 0.0f;
            float k_sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kKWarps; ++w) {
                q_sum += s_q_warp[w];
                k_sum += s_k_warp[w];
            }
            const float q_scale = rsqrtf(q_sum + l2norm_eps) * inv_sqrt_k;
            const float k_scale = rsqrtf(k_sum + l2norm_eps);
            s_q[tid] = q_act * q_scale;
            s_k[tid] = k_act * k_scale;
        }
        __syncthreads();

        const float decay = s_scalars[2];
        const float beta = s_scalars[3];
        float partial_kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            st[r] *= decay;
            partial_kv = fmaf(st[r], s_k[k_base + r], partial_kv);
        }
        s_reduce_kv[k_group][v_col] = partial_kv;
        __syncthreads();

        float kv = 0.0f;
#pragma unroll
        for (int g = 0; g < kKGroups; ++g) {
            kv += s_reduce_kv[g][v_col];
        }
        const float delta = (s_v[v_col] - kv) * beta;
        float partial_o = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            st[r] = fmaf(s_k[k_base + r], delta, st[r]);
            partial_o = fmaf(st[r], s_q[k_base + r], partial_o);
        }
        s_reduce_o[k_group][v_col] = partial_o;
        __syncthreads();

        float o_local = 0.0f;
        if (k_group == 0) {
#pragma unroll
            for (int g = 0; g < kKGroups; ++g) {
                o_local += s_reduce_o[g][v_col];
            }
            float o_sq = o_local * o_local;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                o_sq += __shfl_down_sync(0xFFFFFFFFu, o_sq, mask);
            }
            if (lane == 0) {
                s_o_warp[warp] = o_sq;
            }
        }
        __syncthreads();

        if (k_group == 0) {
            float total_sq = 0.0f;
#pragma unroll
            for (int w = 0; w < kVWarps; ++w) {
                total_sq += s_o_warp[w];
            }
            const float rstd = rsqrtf(total_sq * inv_v_dim + rms_eps);
            const uint64_t out_index =
                token * v_total + v_head * static_cast<uint64_t>(VDim) +
                static_cast<uint64_t>(v_col);
            const float z_value = to_float(z[out_index]);
            const float gate = sigmoid_gate != 0
                                   ? gdn_fast_sigmoid(z_value)
                                   : gdn_fast_silu(z_value);
            store_float(out + out_index,
                        (o_local * rstd) * norm_w * gate);
        }
    }

#pragma unroll
    for (int r = 0; r < 32; ++r) {
        ssm_state[state_head_off +
                  static_cast<uint64_t>(k_base + r) * VDim + state_col] =
            st[r];
    }
}

template <typename T>
__global__ void gdn_update_conv_state_fast_kernel(
    const T* __restrict__ qkv,
    T* __restrict__ conv_state,
    SeqLaunchMetadata meta,
    uint64_t conv_dim) {
    __shared__ uint64_t s_meta[3];
    gdn_fast_resolve_meta(meta, s_meta, threadIdx.x);
    const uint64_t token_offset = s_meta[0];
    const uint64_t seq_len = s_meta[1];
    const uint64_t slot = s_meta[2];
    if (seq_len == 0) {
        return;
    }
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t channel =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         channel < conv_dim; channel += stride) {
        T* dst = conv_state + (slot * conv_dim + channel) * 3ull;
        if (seq_len >= 3) {
#pragma unroll
            for (uint64_t j = 0; j < 3; ++j) {
                const float value = to_float(
                    qkv[(token_offset + seq_len - 3 + j) * conv_dim +
                        channel]);
                store_float(dst + j, value);
            }
        } else {
            const uint64_t keep = 3 - seq_len;
            for (uint64_t j = 0; j < keep; ++j) {
                dst[j] = dst[j + seq_len];
            }
            for (uint64_t j = 0; j < seq_len; ++j) {
                const float value = to_float(
                    qkv[(token_offset + j) * conv_dim + channel]);
                store_float(dst + keep + j, value);
            }
        }
    }
}

template <typename T, int KDim, int VDim>
KestrelStatus launch_gdn_fast_impl(const T* qkv,
                                  const T* z,
                                  const T* b,
                                  const T* a,
                                  const T* conv_weight,
                                  const float* dt_bias,
                                  const float* a_log,
                                  const T* norm_weight,
                                  T* out,
                                  T* conv_state,
                                  float* ssm_state,
                                  const uint32_t* seq_slots,
                                  const uint32_t* query_lens,
                                  int metadata_on_device,
                                  uint64_t num_k_heads,
                                  uint64_t num_v_heads,
                                  uint64_t num_seqs,
                                  float rms_eps,
                                  float l2norm_eps,
                                  int sigmoid_gate,
                                  cudaStream_t stream) {
    constexpr int kKGroups = KDim / 32;
    constexpr unsigned kThreads = static_cast<unsigned>(kKGroups * VDim);
    const uint64_t q_dim = num_k_heads * static_cast<uint64_t>(KDim);
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(VDim);
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const bool device_meta = metadata_on_device != 0;
    const unsigned state_blocks = static_cast<unsigned>(num_v_heads);
    const unsigned conv_blocks =
        grid_stride_blocks(static_cast<size_t>(conv_dim));
    uint64_t token_index = 0;
    for (uint64_t seq = 0; seq < num_seqs; ++seq) {
        SeqLaunchMetadata meta{};
        if (device_meta) {
            meta.use_device = 1;
            meta.query_lens_device = query_lens;
            meta.seq_slots_device = seq_slots;
            meta.seq_index = seq;
        } else {
            const uint64_t slot = seq_slots[seq];
            const uint64_t seq_len = query_lens[seq];
            if (seq_len == 0) {
                continue;
            }
            meta.token_offset = token_index;
            meta.seq_len = seq_len;
            meta.slot = slot;
        }
        gdn_fused_fast_kernel<T, KDim, VDim>
            <<<state_blocks, kThreads, 0, stream>>>(
                qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight,
                conv_state, ssm_state, out, meta, num_k_heads, num_v_heads,
                rms_eps, l2norm_eps, sigmoid_gate);
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        gdn_update_conv_state_fast_kernel<T>
            <<<conv_blocks, 256, 0, stream>>>(qkv, conv_state, meta,
                                              conv_dim);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        if (!device_meta) {
            token_index += meta.seq_len;
        }
    }
    return KESTREL_OK;
}

template <typename T>
KestrelStatus launch_gdn_fast_dims(const T* qkv,
                                  const T* z,
                                  const T* b,
                                  const T* a,
                                  const T* conv_weight,
                                  const float* dt_bias,
                                  const float* a_log,
                                  const T* norm_weight,
                                  T* out,
                                  T* conv_state,
                                  float* ssm_state,
                                  const uint32_t* seq_slots,
                                  const uint32_t* query_lens,
                                  int metadata_on_device,
                                  uint64_t num_k_heads,
                                  uint64_t num_v_heads,
                                  uint64_t key_head_dim,
                                  uint64_t value_head_dim,
                                  uint64_t num_seqs,
                                  float rms_eps,
                                  float l2norm_eps,
                                  int sigmoid_gate,
                                  cudaStream_t stream) {
    if (key_head_dim == 64 && value_head_dim == 64) {
        return launch_gdn_fast_impl<T, 64, 64>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight, out,
            conv_state, ssm_state, seq_slots, query_lens, metadata_on_device,
            num_k_heads, num_v_heads, num_seqs, rms_eps, l2norm_eps,
            sigmoid_gate, stream);
    }
    if (key_head_dim == 64 && value_head_dim == 128) {
        return launch_gdn_fast_impl<T, 64, 128>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight, out,
            conv_state, ssm_state, seq_slots, query_lens, metadata_on_device,
            num_k_heads, num_v_heads, num_seqs, rms_eps, l2norm_eps,
            sigmoid_gate, stream);
    }
    if (key_head_dim == 128 && value_head_dim == 64) {
        return launch_gdn_fast_impl<T, 128, 64>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight, out,
            conv_state, ssm_state, seq_slots, query_lens, metadata_on_device,
            num_k_heads, num_v_heads, num_seqs, rms_eps, l2norm_eps,
            sigmoid_gate, stream);
    }
    return launch_gdn_fast_impl<T, 128, 128>(
        qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight, out,
        conv_state, ssm_state, seq_slots, query_lens, metadata_on_device,
        num_k_heads, num_v_heads, num_seqs, rms_eps, l2norm_eps,
        sigmoid_gate, stream);
}

}  // namespace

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
                             cudaStream_t stream) {
    (void)tokens;
    if (!gdn_fast_supported(key_head_dim, value_head_dim, conv_kernel,
                            num_v_heads) ||
        num_k_heads == 0 || num_seqs == 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gdn_fast_dims<float>(
                static_cast<const float*>(qkv),
                static_cast<const float*>(z),
                static_cast<const float*>(b),
                static_cast<const float*>(a),
                static_cast<const float*>(conv_weight), dt_bias, a_log,
                static_cast<const float*>(norm_weight),
                static_cast<float*>(out), static_cast<float*>(conv_state),
                ssm_state, seq_slots, query_lens, metadata_on_device,
                num_k_heads, num_v_heads, key_head_dim, value_head_dim,
                num_seqs, rms_eps, l2norm_eps, sigmoid_gate, stream);
        case KESTREL_DTYPE_F16:
            return launch_gdn_fast_dims<__half>(
                static_cast<const __half*>(qkv),
                static_cast<const __half*>(z),
                static_cast<const __half*>(b),
                static_cast<const __half*>(a),
                static_cast<const __half*>(conv_weight), dt_bias, a_log,
                static_cast<const __half*>(norm_weight),
                static_cast<__half*>(out),
                static_cast<__half*>(conv_state), ssm_state, seq_slots,
                query_lens, metadata_on_device, num_k_heads, num_v_heads,
                key_head_dim, value_head_dim, num_seqs, rms_eps,
                l2norm_eps, sigmoid_gate, stream);
        case KESTREL_DTYPE_BF16:
            return launch_gdn_fast_dims<__nv_bfloat16>(
                static_cast<const __nv_bfloat16*>(qkv),
                static_cast<const __nv_bfloat16*>(z),
                static_cast<const __nv_bfloat16*>(b),
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(conv_weight), dt_bias,
                a_log, static_cast<const __nv_bfloat16*>(norm_weight),
                static_cast<__nv_bfloat16*>(out),
                static_cast<__nv_bfloat16*>(conv_state), ssm_state,
                seq_slots, query_lens, metadata_on_device, num_k_heads,
                num_v_heads, key_head_dim, value_head_dim, num_seqs,
                rms_eps, l2norm_eps, sigmoid_gate, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

}  // namespace kestrel_nvidia