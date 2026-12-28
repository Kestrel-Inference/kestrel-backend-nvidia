#include "kernels_gdn_fast.h"

#include "kernels_common.cuh"

#include <limits>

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

/* Precompute kernel for GDN: one block handles HPB key heads (q+k channels)
 * or HPB value heads (v channels) for one token. All conv/norm/decay work is
 * token-parallel and independent of the recurrent state, so it runs before
 * the state kernel in parallel across every token of the batch. It also
 * updates the conv history for each channel once (for the token at position
 * 0 of each sequence). Outputs:
 *   ws_qkv[token, 0..q_dim)          normalized q
 *   ws_qkv[token, q_dim..2*q_dim)    normalized k
 *   ws_qkv[token, 2*q_dim..conv_dim) silu(conv) v
 *   ws_scalar[(token*hv + vh)*2]     decay, beta */
template <typename T, int HPB>
__global__ void gdn_precompute_kernel(const T* __restrict__ qkv,
                                      const T* __restrict__ b,
                                      const T* __restrict__ a,
                                      const T* __restrict__ conv_weight,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ a_log,
                                      T* __restrict__ conv_state,
                                      float* __restrict__ ws_qkv,
                                      float* __restrict__ ws_scalar,
                                      SeqLaunchMetadata meta,
                                      uint64_t num_k_heads,
                                      uint64_t num_v_heads,
                                      uint64_t num_seqs,
                                      uint64_t ws_base,
                                      float l2norm_eps) {
    constexpr int KDim = 128;
    constexpr int VDim = 128;
    static_assert(HPB == 1 || HPB == 4, "gdn precompute HPB 1 or 4");
    __shared__ uint64_t s_meta[5];
    __shared__ float s_reduce_q[4 * HPB];
    __shared__ float s_reduce_k[4 * HPB];
    const unsigned tid = threadIdx.x;
    const uint64_t khead_blocks = num_k_heads / static_cast<uint64_t>(HPB);
    const uint64_t blocks_per_token = khead_blocks +
                                      num_v_heads / static_cast<uint64_t>(HPB);
    const uint64_t block_token =
        static_cast<uint64_t>(blockIdx.x) / blocks_per_token;
    const uint64_t head_block =
        static_cast<uint64_t>(blockIdx.x) % blocks_per_token;
    if (tid == 0u) {
        uint64_t seq_start = 0;
        uint64_t seq_len = 0;
        uint64_t slot = 0;
        uint64_t pos = 0;
        uint64_t token = 0;
        token = ws_base + block_token;
        if (meta.use_device == 0) {
            seq_start = meta.token_offset;
            seq_len = meta.seq_len;
            slot = meta.slot;
            pos = token - seq_start;
        } else {
            uint64_t offset = 0;
            uint64_t found = num_seqs;
            for (uint64_t s = 0; s < num_seqs; ++s) {
                const uint64_t len = static_cast<uint64_t>(
                    meta.query_lens_device[s]);
                if (token < offset + len) {
                    found = s;
                    break;
                }
                offset += len;
            }
            if (found < num_seqs) {
                seq_start = offset;
                seq_len = static_cast<uint64_t>(
                    meta.query_lens_device[found]);
                slot = static_cast<uint64_t>(
                    meta.seq_slots_device[found]);
                pos = token - offset;
            }
        }
        s_meta[0] = seq_start;
        s_meta[1] = seq_len;
        s_meta[2] = slot;
        s_meta[3] = pos;
        s_meta[4] = token;
    }
    __syncthreads();
    const uint64_t seq_start = s_meta[0];
    const uint64_t seq_len = s_meta[1];
    const uint64_t slot = s_meta[2];
    const uint64_t pos = s_meta[3];
    const uint64_t token = s_meta[4];
    if (seq_len == 0) {
        return;
    }
    const int local_head = static_cast<int>(tid) / KDim;
    const int ch_local = static_cast<int>(tid) - local_head * KDim;
    const int lane = static_cast<int>(tid) & 31;
    const int warp = static_cast<int>(tid) >> 5;
    const uint64_t q_dim = num_k_heads * static_cast<uint64_t>(KDim);
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(VDim);
    const uint64_t conv_dim = 2ull * q_dim + v_total;

    auto conv_channel = [&](uint64_t ch) -> float {
        const float w0 = to_float(conv_weight[ch * 4ull + 0ull]);
        const float w1 = to_float(conv_weight[ch * 4ull + 1ull]);
        const float w2 = to_float(conv_weight[ch * 4ull + 2ull]);
        const float w3 = to_float(conv_weight[ch * 4ull + 3ull]);
        float h0 = 0.0f;
        float h1 = 0.0f;
        float h2 = 0.0f;
        if (pos >= 3) {
            h0 = to_float(qkv[(token - 3ull) * conv_dim + ch]);
            h1 = to_float(qkv[(token - 2ull) * conv_dim + ch]);
            h2 = to_float(qkv[(token - 1ull) * conv_dim + ch]);
        } else {
            const uint64_t hist = (slot * conv_dim + ch) * 3ull;
            const float s0 = to_float(conv_state[hist + 0ull]);
            const float s1 = to_float(conv_state[hist + 1ull]);
            const float s2 = to_float(conv_state[hist + 2ull]);
            if (pos == 0) {
                h0 = s0;
                h1 = s1;
                h2 = s2;
            } else if (pos == 1) {
                h0 = s1;
                h1 = s2;
                h2 = to_float(qkv[seq_start * conv_dim + ch]);
            } else {
                h0 = s2;
                h1 = to_float(qkv[seq_start * conv_dim + ch]);
                h2 = to_float(qkv[(seq_start + 1ull) * conv_dim + ch]);
            }
        }
        const float raw = to_float(qkv[token * conv_dim + ch]);
        const float conv =
            fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, raw * w3)));
        return gdn_fast_silu(conv);
    };


    if (head_block < khead_blocks) {
        const uint64_t head =
            head_block * static_cast<uint64_t>(HPB) +
            static_cast<uint64_t>(local_head);
        const uint64_t q_ch = head * static_cast<uint64_t>(KDim) +
                              static_cast<uint64_t>(ch_local);
        const uint64_t k_ch = q_dim + q_ch;
        const float q_act = conv_channel(q_ch);
        const float k_act = conv_channel(k_ch);
        float q_sq = q_act * q_act;
        float k_sq = k_act * k_act;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            q_sq += __shfl_down_sync(0xFFFFFFFFu, q_sq, mask);
            k_sq += __shfl_down_sync(0xFFFFFFFFu, k_sq, mask);
        }
        if (lane == 0) {
            s_reduce_q[warp] = q_sq;
            s_reduce_k[warp] = k_sq;
        }
        __syncthreads();
        const int base = local_head * 4;
        const float q_sum =
            ((s_reduce_q[base + 0] + s_reduce_q[base + 1]) +
             s_reduce_q[base + 2]) +
            s_reduce_q[base + 3];
        const float k_sum =
            ((s_reduce_k[base + 0] + s_reduce_k[base + 1]) +
             s_reduce_k[base + 2]) +
            s_reduce_k[base + 3];
        const float inv_sqrt_k = 0.08838834764831844f;
        const float q_scale =
            rsqrtf(q_sum + l2norm_eps) * inv_sqrt_k;
        const float k_scale = rsqrtf(k_sum + l2norm_eps);
        ws_qkv[block_token * conv_dim + q_ch] = q_act * q_scale;
        ws_qkv[block_token * conv_dim + k_ch] = k_act * k_scale;
    } else {
        const uint64_t v_head =
            (head_block - khead_blocks) * static_cast<uint64_t>(HPB) +
            static_cast<uint64_t>(local_head);
        const uint64_t v_ch = 2ull * q_dim +
                              v_head * static_cast<uint64_t>(VDim) +
                              static_cast<uint64_t>(ch_local);
        const float v_act = conv_channel(v_ch);
        ws_qkv[block_token * conv_dim + v_ch] = v_act;
        if (ch_local == 0) {
            const uint64_t scalar_index =
                token * num_v_heads + v_head;
            const uint64_t ws_scalar_index =
                block_token * num_v_heads + v_head;
            const float a_value = to_float(a[scalar_index]);
            const float b_value = to_float(b[scalar_index]);
            const float neg_exp_a = -expf(a_log[v_head]);
            const float softplus =
                gdn_fast_softplus(a_value + dt_bias[v_head]);
            const uint64_t scalar_base = ws_scalar_index * 2ull;
            ws_scalar[scalar_base + 0ull] = expf(neg_exp_a * softplus);
            ws_scalar[scalar_base + 1ull] = gdn_fast_sigmoid(b_value);
        }
    }
}


/* Multi-token GDN precompute for KDim=VDim=128: one warp per 128-channel
 * head slice (q, k, or v) processes up to kPreTokens consecutive tokens
 * sequentially, keeping the 3-tap convolution history and weights in
 * registers. This reads each qkv row once, avoids block-wide barriers, and
 * writes normalized q/k and gated v values directly to the chunk workspace. */
template <typename T>
__global__ __launch_bounds__(512, 1) void gdn_precompute_multi_kernel(
    const T* __restrict__ qkv,
    const T* __restrict__ b,
    const T* __restrict__ a,
    const T* __restrict__ conv_weight,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const T* __restrict__ conv_state,
    float* __restrict__ ws_qkv,
    float* __restrict__ ws_scalar,
    SeqLaunchMetadata meta,
    uint64_t num_k_heads,
    uint64_t num_v_heads,
    uint64_t chunk_len,
    uint64_t ws_base,
    float l2norm_eps) {
    constexpr int kPreTokens = 8;
    const uint64_t tid = threadIdx.x;
    const uint64_t warp = tid >> 5;
    const uint64_t lane = tid & 31u;
    const uint64_t slices = 2ull * num_k_heads + num_v_heads;
    const uint64_t slice =
        static_cast<uint64_t>(blockIdx.y) * 16ull + warp;
    if (slice >= slices) {
        return;
    }
    uint64_t seq_start = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    if (meta.use_device != 0) {
        seq_start = 0;
        seq_len = static_cast<uint64_t>(meta.query_lens_device[0]);
        slot = static_cast<uint64_t>(meta.seq_slots_device[0]);
    } else {
        seq_start = meta.token_offset;
        seq_len = meta.seq_len;
        slot = meta.slot;
    }
    if (seq_len == 0) {
        return;
    }
    const uint64_t q_dim = num_k_heads * 128ull;
    const uint64_t v_total = num_v_heads * 128ull;
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const uint64_t local_start =
        static_cast<uint64_t>(blockIdx.x) * kPreTokens;
    if (local_start >= chunk_len) {
        return;
    }
    uint64_t ntok = chunk_len - local_start;
    if (ntok > kPreTokens) {
        ntok = kPreTokens;
    }
    const bool is_q = slice < num_k_heads;
    const bool is_k = !is_q && slice < 2ull * num_k_heads;
    const bool is_v = slice >= 2ull * num_k_heads;
    uint64_t head = 0;
    uint64_t ch_base = 0;
    if (is_q) {
        head = slice;
        ch_base = head * 128ull + lane * 4ull;
    } else if (is_k) {
        head = slice - num_k_heads;
        ch_base = q_dim + head * 128ull + lane * 4ull;
    } else {
        head = slice - 2ull * num_k_heads;
        ch_base = 2ull * q_dim + head * 128ull + lane * 4ull;
    }
    float w0[4];
    float w1[4];
    float w2[4];
    float w3[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint64_t ch = ch_base + static_cast<uint64_t>(c);
        w0[c] = to_float(conv_weight[ch * 4ull + 0ull]);
        w1[c] = to_float(conv_weight[ch * 4ull + 1ull]);
        w2[c] = to_float(conv_weight[ch * 4ull + 2ull]);
        w3[c] = to_float(conv_weight[ch * 4ull + 3ull]);
    }
    float h0[4];
    float h1[4];
    float h2[4];
    const uint64_t first_token = ws_base + local_start;
    const uint64_t first_pos =
        first_token >= seq_start ? first_token - seq_start : 0;
    if (first_pos >= 3) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint64_t ch = ch_base + static_cast<uint64_t>(c);
            h0[c] = to_float(qkv[(first_token - 3) * conv_dim + ch]);
            h1[c] = to_float(qkv[(first_token - 2) * conv_dim + ch]);
            h2[c] = to_float(qkv[(first_token - 1) * conv_dim + ch]);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint64_t ch = ch_base + static_cast<uint64_t>(c);
            const uint64_t hist = (slot * conv_dim + ch) * 3ull;
            h0[c] = to_float(conv_state[hist + 0ull]);
            h1[c] = to_float(conv_state[hist + 1ull]);
            h2[c] = to_float(conv_state[hist + 2ull]);
        }
    }
    float neg_exp_a = 0.0f;
    float dt_b = 0.0f;
    if (is_v && lane == 0u) {
        neg_exp_a = -expf(a_log[head]);
        dt_b = dt_bias[head];
    }
    const float inv_sqrt_k = 0.08838834764831844f;
    for (uint64_t t = 0; t < ntok; ++t) {
        const uint64_t local = local_start + t;
        const uint64_t token = ws_base + local;
        const uint64_t pos = token >= seq_start ? token - seq_start : 0;
        float val[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint64_t ch = ch_base + static_cast<uint64_t>(c);
            const float raw = to_float(qkv[token * conv_dim + ch]);
            const float conv = fmaf(
                h0[c], w0[c],
                fmaf(h1[c], w1[c],
                     fmaf(h2[c], w2[c], raw * w3[c])));
            h0[c] = h1[c];
            h1[c] = h2[c];
            h2[c] = raw;
            val[c] = gdn_fast_silu(conv);
        }
        if (is_v) {
            float4 out4 = make_float4(val[0], val[1], val[2], val[3]);
            *reinterpret_cast<float4*>(&ws_qkv[local * conv_dim + ch_base]) =
                out4;
            if (lane == 0u) {
                const uint64_t scalar_index = token * num_v_heads + head;
                const uint64_t ws_scalar_index =
                    local * num_v_heads + head;
                const float a_value = to_float(a[scalar_index]);
                const float b_value = to_float(b[scalar_index]);
                const float softplus =
                    gdn_fast_softplus(a_value + dt_b);
                ws_scalar[ws_scalar_index * 2ull + 0ull] =
                    expf(neg_exp_a * softplus);
                ws_scalar[ws_scalar_index * 2ull + 1ull] =
                    gdn_fast_sigmoid(b_value);
            }
        } else {
            float sq = (val[0] * val[0] + val[2] * val[2]) +
                       (val[1] * val[1] + val[3] * val[3]);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
            const float scale = is_q
                                    ? rsqrtf(sq + l2norm_eps) * inv_sqrt_k
                                    : rsqrtf(sq + l2norm_eps);
            float4 out4 = make_float4(val[0] * scale, val[1] * scale,
                                      val[2] * scale, val[3] * scale);
            *reinterpret_cast<float4*>(&ws_qkv[local * conv_dim + ch_base]) =
                out4;
        }
        (void)pos;
    }
}

/* State-only GDN kernel for KDim=VDim=128 using a lane-per-column layout.
 * Each block handles one value head with 16 warps; each warp owns 8 value
 * columns (one per lane&7) and 4 lane row-groups (lane>>3) partition the 128
 * key rows. Therefore the K reduction is a 2-step shfl_xor within the warp
 * (masks 8 and 16) instead of shared-memory barriers, and the per-token state
 * recurrence needs 32 registers per thread. q/k slices are loaded as float4
 * chunks from the precompute workspace. The block writes unnormalized outputs
 * and one sum-of-squares scalar per (token, head); a highly parallel epilogue
 * kernel applies the gated RMSNorm, hiding the z load and gate latency that
 * would otherwise serialize the per-token state loop. */
template <typename T>
__global__ void gdn_state_lane_kernel(const float* __restrict__ ws_qkv,
                                      const float* __restrict__ ws_scalar,
                                      float* __restrict__ ws_o_raw,
                                      float* __restrict__ ws_partial,
                                      float* __restrict__ ssm_state,
                                      SeqLaunchMetadata meta,
                                      uint64_t num_k_heads,
                                      uint64_t num_v_heads,
                                      uint64_t pos_begin,
                                      uint64_t chunk_tokens,
                                      uint64_t ws_base) {
    constexpr int KDim = 128;
    constexpr int VDim = 128;
    __shared__ float s_wsq[2][16];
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_in_warp = lane & 7;
    const int row_group = lane >> 3;
    const uint64_t v_col =
        static_cast<uint64_t>(warp) * 8ull + static_cast<uint64_t>(col_in_warp);
    const int row_base = row_group * 32;
    const uint64_t gqa_ratio = num_v_heads / num_k_heads;
    const uint64_t k_head = v_head / gqa_ratio;
    const uint64_t q_dim = num_k_heads * static_cast<uint64_t>(KDim);
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(VDim);
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const uint64_t q_ch_base =
        k_head * static_cast<uint64_t>(KDim) +
        static_cast<uint64_t>(row_base);
    const uint64_t k_ch_base =
        q_dim + k_head * static_cast<uint64_t>(KDim) +
        static_cast<uint64_t>(row_base);
    const uint64_t v_ch =
        2ull * q_dim + v_head * static_cast<uint64_t>(VDim) + v_col;
    const uint64_t state_head_off =
        (slot * num_v_heads + v_head) *
        static_cast<uint64_t>(KDim) * static_cast<uint64_t>(VDim);
    float st[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        st[r] = __ldg(ssm_state + state_head_off +
                      static_cast<uint64_t>(row_base + r) * VDim + v_col);
    }
    uint64_t pos_end = pos_begin + chunk_tokens;
    if (pos_end > seq_len) {
        pos_end = seq_len;
    }
    int parity = 0;
    for (uint64_t pos = pos_begin; pos < pos_end; ++pos) {
        const uint64_t token = token_offset + pos;
        const uint64_t rel = token - ws_base;
        const uint64_t row = rel * conv_dim;
        const float decay =
            ws_scalar[(rel * num_v_heads + v_head) * 2ull + 0ull];
        const float beta =
            ws_scalar[(rel * num_v_heads + v_head) * 2ull + 1ull];
        const float v_act = ws_qkv[row + v_ch];
        float partial_kv = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 kl = *reinterpret_cast<const float4*>(
                ws_qkv + row + k_ch_base +
                static_cast<uint64_t>(c) * 4ull);
            const float karr[4] = {kl.x, kl.y, kl.z, kl.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = c * 4 + j;
                st[r] *= decay;
                partial_kv = fmaf(st[r], karr[j], partial_kv);
            }
        }
        partial_kv += __shfl_xor_sync(0xFFFFFFFFu, partial_kv, 8);
        partial_kv += __shfl_xor_sync(0xFFFFFFFFu, partial_kv, 16);
        const float delta = (v_act - partial_kv) * beta;
        float partial_o = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 kl = *reinterpret_cast<const float4*>(
                ws_qkv + row + k_ch_base +
                static_cast<uint64_t>(c) * 4ull);
            const float4 ql = *reinterpret_cast<const float4*>(
                ws_qkv + row + q_ch_base +
                static_cast<uint64_t>(c) * 4ull);
            const float karr[4] = {kl.x, kl.y, kl.z, kl.w};
            const float qarr[4] = {ql.x, ql.y, ql.z, ql.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = c * 4 + j;
                st[r] = fmaf(karr[j], delta, st[r]);
                partial_o = fmaf(st[r], qarr[j], partial_o);
            }
        }
        partial_o += __shfl_xor_sync(0xFFFFFFFFu, partial_o, 8);
        partial_o += __shfl_xor_sync(0xFFFFFFFFu, partial_o, 16);
        if (row_group == 0) {
            ws_o_raw[rel * v_total +
                     v_head * static_cast<uint64_t>(VDim) + v_col] =
                partial_o;
        }
        float sq = partial_o * partial_o;
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        if (lane == 0) {
            s_wsq[parity][warp] = sq;
        }
        __syncthreads();
        if (tid == 0) {
            float block_sq = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                block_sq += s_wsq[parity][w];
            }
            ws_partial[rel * num_v_heads + v_head] = block_sq;
        }
        parity ^= 1;
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        ssm_state[state_head_off +
                  static_cast<uint64_t>(row_base + r) * VDim + v_col] = st[r];
    }
}


__device__ __forceinline__ void gdn_fast_cp16(void* smem, const void* gmem) {
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(addr), "l"(gmem));
}
__device__ __forceinline__ void gdn_fast_cp8(void* smem, const void* gmem) {
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :
                 : "r"(addr), "l"(gmem));
}
__device__ __forceinline__ void gdn_fast_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void gdn_fast_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ void gdn_fast_cp_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}

/* Batched fused GDN state recurrence and gated RMSNorm epilogue for
 * KDim=VDim=128. One block per value head (512 threads). Tokens are staged in
 * batches of 16 through double-buffered shared memory with cp.async; the
 * per-token recurrence loop has no block-wide barriers because raw outputs are
 * accumulated in shared memory and normalized once per batch. All 16 warps
 * cooperatively process one token each in the epilogue. */
template <typename T>
__global__ __launch_bounds__(512, 1) void gdn_state_batch_kernel(
    const float* __restrict__ ws_qkv,
    const float* __restrict__ ws_scalar,
    const T* __restrict__ z,
    const T* __restrict__ norm_weight,
    T* __restrict__ out,
    float* __restrict__ ssm_state,
    SeqLaunchMetadata meta,
    uint64_t num_k_heads,
    uint64_t num_v_heads,
    uint64_t pos_begin,
    uint64_t chunk_tokens,
    uint64_t ws_base,
    float rms_eps,
    int sigmoid_gate) {
    constexpr int KDim = 128;
    constexpr int VDim = 128;
    constexpr int kBatch = 16;
    constexpr int kQKStride = 144;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_q = reinterpret_cast<float*>(smem_raw);
    float* s_k = s_q + 2 * kBatch * kQKStride;
    float* s_v = s_k + 2 * kBatch * kQKStride;
    float* s_sc = s_v + 2 * kBatch * VDim;
    T* s_z = reinterpret_cast<T*>(s_sc + 2 * kBatch * 2);
    float* s_o = reinterpret_cast<float*>(s_z + 2 * kBatch * VDim);
    float* s_norm = s_o + kBatch * VDim;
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
    uint64_t pos_end = pos_begin + chunk_tokens;
    if (pos_end > seq_len) {
        pos_end = seq_len;
    }
    if (pos_begin >= pos_end) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_in_warp = lane & 7;
    const int row_group = lane >> 3;
    const uint64_t v_col =
        static_cast<uint64_t>(warp) * 8ull + static_cast<uint64_t>(col_in_warp);
    const int row_base = row_group * 32;
    const uint64_t gqa_ratio = num_v_heads / num_k_heads;
    const uint64_t k_head = v_head / gqa_ratio;
    const uint64_t q_dim = num_k_heads * static_cast<uint64_t>(KDim);
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(VDim);
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const uint64_t q_ch_base =
        k_head * static_cast<uint64_t>(KDim);
    const uint64_t k_ch_base = q_dim + q_ch_base;
    const uint64_t v_ch_base =
        2ull * q_dim + v_head * static_cast<uint64_t>(VDim);
    const uint64_t state_head_off =
        (slot * num_v_heads + v_head) *
        static_cast<uint64_t>(KDim) * static_cast<uint64_t>(VDim);
    const float inv_v_dim = 1.0f / static_cast<float>(VDim);

    for (int i = tid; i < VDim; i += 512) {
        s_norm[i] = to_float(norm_weight[i]);
    }

    const uint64_t ntok_total = pos_end - pos_begin;
    const int num_batches =
        static_cast<int>((ntok_total + kBatch - 1) / kBatch);
    auto issue_load = [&](int batch_idx, int buf) {
        const uint64_t pos_base =
            pos_begin + static_cast<uint64_t>(batch_idx) * kBatch;
        const int ntok = static_cast<int>(
            ntok_total - static_cast<uint64_t>(batch_idx) * kBatch <
                    static_cast<uint64_t>(kBatch)
                ? ntok_total - static_cast<uint64_t>(batch_idx) * kBatch
                : static_cast<uint64_t>(kBatch));
        const uint64_t rel_base =
            token_offset + pos_base - ws_base;
        const int qkv_chunks = ntok * 96;
        for (int idx = tid; idx < qkv_chunks; idx += 512) {
            const int t = idx / 96;
            const int rem = idx - t * 96;
            const int which = rem >> 5;
            const int g = rem & 31;
            const uint64_t rel = rel_base + static_cast<uint64_t>(t);
            const float* row = ws_qkv + rel * conv_dim;
            if (which == 0) {
                gdn_fast_cp16(
                    &s_q[((buf * kBatch + t) * kQKStride) +
                         (g >> 3) * 36 + (g & 7) * 4],
                    row + q_ch_base + static_cast<uint64_t>(g) * 4);
            } else if (which == 1) {
                gdn_fast_cp16(
                    &s_k[((buf * kBatch + t) * kQKStride) +
                         (g >> 3) * 36 + (g & 7) * 4],
                    row + k_ch_base + static_cast<uint64_t>(g) * 4);
            } else {
                gdn_fast_cp16(
                    &s_v[(buf * kBatch + t) * VDim +
                         static_cast<uint64_t>(g) * 4],
                    row + v_ch_base + static_cast<uint64_t>(g) * 4);
            }
        }
        for (int t = tid; t < ntok; t += 512) {
            const uint64_t rel = rel_base + static_cast<uint64_t>(t);
            gdn_fast_cp8(
                &s_sc[(buf * kBatch + t) * 2],
                ws_scalar +
                    (rel * num_v_heads + v_head) * 2ull);
        }
        constexpr int kZChunkElems = static_cast<int>(16u / sizeof(T));
        constexpr int kZChunks = VDim / kZChunkElems;
        const int z_total = ntok * kZChunks;
        for (int idx = tid; idx < z_total; idx += 512) {
            const int t = idx / kZChunks;
            const int c = idx - t * kZChunks;
            const uint64_t token =
                token_offset + pos_base + static_cast<uint64_t>(t);
            gdn_fast_cp16(
                &s_z[(buf * kBatch + t) * VDim + c * kZChunkElems],
                z + token * v_total + v_head * VDim +
                    static_cast<uint64_t>(c) * kZChunkElems);
        }
        gdn_fast_cp_commit();
    };

    issue_load(0, 0);
    float st[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        st[r] = __ldg(ssm_state + state_head_off +
                      static_cast<uint64_t>(row_base + r) * VDim + v_col);
    }
    __syncthreads();
    for (int b = 0; b < num_batches; ++b) {
        const int cur = b & 1;
        if (b + 1 < num_batches) {
            issue_load(b + 1, cur ^ 1);
            gdn_fast_cp_wait1();
        } else {
            gdn_fast_cp_wait0();
        }
        __syncthreads();
        const uint64_t pos_base =
            pos_begin + static_cast<uint64_t>(b) * kBatch;
        const int ntok = static_cast<int>(
            ntok_total - static_cast<uint64_t>(b) * kBatch <
                    static_cast<uint64_t>(kBatch)
                ? ntok_total - static_cast<uint64_t>(b) * kBatch
                : static_cast<uint64_t>(kBatch));
        const uint64_t rel_base = token_offset + pos_base - ws_base;
        for (int t = 0; t < ntok; ++t) {
            const uint64_t rel = rel_base + static_cast<uint64_t>(t);
            const float decay = s_sc[(cur * kBatch + t) * 2 + 0];
            const float beta = s_sc[(cur * kBatch + t) * 2 + 1];
            const float v_act =
                s_v[(cur * kBatch + t) * VDim + v_col];
            const float* kptr = &s_k[(cur * kBatch + t) * kQKStride +
                                     row_group * 36];
            const float* qptr = &s_q[(cur * kBatch + t) * kQKStride +
                                     row_group * 36];
            float kreg[32];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kv =
                    *reinterpret_cast<const float4*>(kptr + c * 4);
                kreg[c * 4 + 0] = kv.x;
                kreg[c * 4 + 1] = kv.y;
                kreg[c * 4 + 2] = kv.z;
                kreg[c * 4 + 3] = kv.w;
            }
            float pk0 = 0.0f;
            float pk1 = 0.0f;
            float pk2 = 0.0f;
            float pk3 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; r += 4) {
                st[r + 0] *= decay;
                pk0 = fmaf(st[r + 0], kreg[r + 0], pk0);
                st[r + 1] *= decay;
                pk1 = fmaf(st[r + 1], kreg[r + 1], pk1);
                st[r + 2] *= decay;
                pk2 = fmaf(st[r + 2], kreg[r + 2], pk2);
                st[r + 3] *= decay;
                pk3 = fmaf(st[r + 3], kreg[r + 3], pk3);
            }
            float pk = (pk0 + pk2) + (pk1 + pk3);
            pk += __shfl_xor_sync(0xFFFFFFFFu, pk, 8);
            pk += __shfl_xor_sync(0xFFFFFFFFu, pk, 16);
            const float delta = (v_act - pk) * beta;
            float po0 = 0.0f;
            float po1 = 0.0f;
            float po2 = 0.0f;
            float po3 = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 ql =
                    *reinterpret_cast<const float4*>(qptr + c * 4);
                const int r = c * 4;
                st[r + 0] = fmaf(kreg[r + 0], delta, st[r + 0]);
                po0 = fmaf(st[r + 0], ql.x, po0);
                st[r + 1] = fmaf(kreg[r + 1], delta, st[r + 1]);
                po1 = fmaf(st[r + 1], ql.y, po1);
                st[r + 2] = fmaf(kreg[r + 2], delta, st[r + 2]);
                po2 = fmaf(st[r + 2], ql.z, po2);
                st[r + 3] = fmaf(kreg[r + 3], delta, st[r + 3]);
                po3 = fmaf(st[r + 3], ql.w, po3);
            }
            float po = (po0 + po2) + (po1 + po3);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 8);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 16);
            if (row_group == 0) {
                s_o[t * VDim + v_col] = po;
            }
            (void)rel;
        }
        __syncthreads();
        if (warp < ntok) {
            const uint64_t token =
                token_offset + pos_base + static_cast<uint64_t>(warp);
            const float4 o4 = *reinterpret_cast<const float4*>(
                &s_o[warp * VDim + lane * 4]);
            float sq = (o4.x * o4.x + o4.z * o4.z) +
                       (o4.y * o4.y + o4.w * o4.w);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
            const float rstd = rsqrtf(sq * inv_v_dim + rms_eps);
            const float4 nw = *reinterpret_cast<const float4*>(
                &s_norm[lane * 4]);
            const T* zrow =
                &s_z[(cur * kBatch + warp) * VDim + lane * 4];
            const uint64_t out_index =
                token * v_total + v_head * VDim +
                static_cast<uint64_t>(lane) * 4;
            const float vals[4] = {o4.x, o4.y, o4.z, o4.w};
            const float nws[4] = {nw.x, nw.y, nw.z, nw.w};
            alignas(16) T res[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float zv = to_float(zrow[j]);
                const float gate = sigmoid_gate != 0
                                       ? gdn_fast_sigmoid(zv)
                                       : gdn_fast_silu(zv);
                store_float(&res[j], (vals[j] * rstd) * nws[j] * gate);
            }
            if constexpr (sizeof(T) == 4) {
                const uint4 packed = *reinterpret_cast<const uint4*>(res);
                *reinterpret_cast<uint4*>(out + out_index) = packed;
            } else {
                const uint2 packed = *reinterpret_cast<const uint2*>(res);
                *reinterpret_cast<uint2*>(out + out_index) = packed;
            }
        }
        if (b + 1 < num_batches) {
            __syncthreads();
        }
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        ssm_state[state_head_off +
                  static_cast<uint64_t>(row_base + r) * VDim + v_col] =
            st[r];
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define KESTREL_GDN_F32X2_ARCH 1
#else
#define KESTREL_GDN_F32X2_ARCH 0
#endif

union GdnF32x2 {
    float2 f;
    unsigned long long u;
};

__device__ __forceinline__ unsigned long long gdn_pack_f32x2(float a,
                                                              float b) {
    GdnF32x2 value;
    value.f = make_float2(a, b);
    return value.u;
}

__device__ __forceinline__ float2 gdn_unpack_f32x2(unsigned long long bits) {
    GdnF32x2 value;
    value.u = bits;
    return value.f;
}

__device__ __forceinline__ unsigned long long gdn_mul_f32x2(
    unsigned long long a, unsigned long long b) {
#if KESTREL_GDN_F32X2_ARCH
    unsigned long long result;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(result)
        : "l"(a), "l"(b));
    return result;
#else
    const float2 af = gdn_unpack_f32x2(a);
    const float2 bf = gdn_unpack_f32x2(b);
    return gdn_pack_f32x2(af.x * bf.x, af.y * bf.y);
#endif
}

__device__ __forceinline__ unsigned long long gdn_fma_f32x2(
    unsigned long long a, unsigned long long b, unsigned long long c) {
#if KESTREL_GDN_F32X2_ARCH
    unsigned long long result;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(result)
        : "l"(a), "l"(b), "l"(c));
    return result;
#else
    const float2 af = gdn_unpack_f32x2(a);
    const float2 bf = gdn_unpack_f32x2(b);
    const float2 cf = gdn_unpack_f32x2(c);
    return gdn_pack_f32x2(fmaf(af.x, bf.x, cf.x),
                          fmaf(af.y, bf.y, cf.y));
#endif
}

__device__ __forceinline__ void gdn_state_load_packed(
    const float* __restrict__ ssm_state, uint64_t state_head_off,
    int row_base, uint64_t v_col, unsigned long long st2[16]) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float a = __ldg(
            ssm_state + state_head_off +
            static_cast<uint64_t>(row_base + 2 * j) * 128ull + v_col);
        const float b = __ldg(
            ssm_state + state_head_off +
            static_cast<uint64_t>(row_base + 2 * j + 1) * 128ull + v_col);
        st2[j] = gdn_pack_f32x2(a, b);
    }
}

__device__ __forceinline__ void gdn_state_store_packed(
    float* __restrict__ ssm_state, uint64_t state_head_off, int row_base,
    uint64_t v_col, const unsigned long long st2[16]) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float2 value = gdn_unpack_f32x2(st2[j]);
        ssm_state[state_head_off +
                  static_cast<uint64_t>(row_base + 2 * j) * 128ull + v_col] =
            value.x;
        ssm_state[state_head_off +
                  static_cast<uint64_t>(row_base + 2 * j + 1) * 128ull +
                  v_col] = value.y;
    }
}

__device__ __forceinline__ void gdn_state_step_packed(
    unsigned long long st2[16],
    const float* __restrict__ kptr,
    const float* __restrict__ qptr,
    float decay, float beta, float v_act,
    int row_group, float* __restrict__ o_row, uint64_t v_col) {
    const unsigned long long decay2 = gdn_pack_f32x2(decay, decay);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        asm("mul.rn.f32x2 %0, %0, %1;"
            : "+l"(st2[j])
            : "l"(decay2));
    }
    unsigned long long k2[16];
    const ulonglong2* kp = reinterpret_cast<const ulonglong2*>(kptr);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const ulonglong2 p = kp[c];
        k2[2 * c] = p.x;
        k2[2 * c + 1] = p.y;
    }
    unsigned long long acc01 = 0ull;
    unsigned long long acc23 = 0ull;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if ((j & 1) == 0) {
            asm("fma.rn.f32x2 %0, %1, %2, %0;"
                : "+l"(acc01)
                : "l"(st2[j]), "l"(k2[j]));
        } else {
            asm("fma.rn.f32x2 %0, %1, %2, %0;"
                : "+l"(acc23)
                : "l"(st2[j]), "l"(k2[j]));
        }
    }
    const float2 a01 = gdn_unpack_f32x2(acc01);
    const float2 a23 = gdn_unpack_f32x2(acc23);
    float pk = (a01.x + a23.x) + (a01.y + a23.y);
    pk += __shfl_xor_sync(0xFFFFFFFFu, pk, 8);
    pk += __shfl_xor_sync(0xFFFFFFFFu, pk, 16);
    const float delta = (v_act - pk) * beta;
    const unsigned long long delta2 = gdn_pack_f32x2(delta, delta);
    acc01 = 0ull;
    acc23 = 0ull;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const ulonglong2 qp =
            reinterpret_cast<const ulonglong2*>(qptr)[c];
        const int j0 = c * 2;
        const int j1 = j0 + 1;
        asm("fma.rn.f32x2 %0, %1, %2, %0;"
            : "+l"(st2[j0])
            : "l"(k2[j0]), "l"(delta2));
        asm("fma.rn.f32x2 %0, %1, %2, %0;"
            : "+l"(st2[j1])
            : "l"(k2[j1]), "l"(delta2));
        asm("fma.rn.f32x2 %0, %1, %2, %0;"
            : "+l"(acc01)
            : "l"(st2[j0]), "l"(qp.x));
        asm("fma.rn.f32x2 %0, %1, %2, %0;"
            : "+l"(acc23)
            : "l"(st2[j1]), "l"(qp.y));
    }
    const float2 b01 = gdn_unpack_f32x2(acc01);
    const float2 b23 = gdn_unpack_f32x2(acc23);
    float po = (b01.x + b23.x) + (b01.y + b23.y);
    po += __shfl_xor_sync(0xFFFFFFFFu, po, 8);
    po += __shfl_xor_sync(0xFFFFFFFFu, po, 16);
    if (row_group == 0) {
        o_row[v_col] = po;
    }
}

/* Fused GDN prefill kernel for KDim=VDim=128 with arbitrary token counts.
 * Each (value head, sequence) block keeps the full 128x128 SSM state in
 * registers for the whole sequence (read once, written once), computes the
 * 3-tap depthwise convolution, L2 normalization, and decay/beta scalars
 * directly from the BF16/F16/F32 inputs into shared memory per 16-token
 * batch, runs the packed f32x2 recurrence without workspace traffic, and
 * fuses the gated RMSNorm epilogue. Conv-state history updates remain in the
 * existing tail kernel after the launch. */
template <typename T>
__global__ __launch_bounds__(512, 1) void gdn_prefill_fused_kernel(
    const T* __restrict__ qkv,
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
    constexpr int KDim = 128;
    constexpr int VDim = 128;
    constexpr int kBatch = sizeof(T) == 4 ? 8 : 16;
    constexpr int kQKStride = 144;
    __shared__ __align__(16) float s_q[kBatch * kQKStride];
    __shared__ __align__(16) float s_k[kBatch * kQKStride];
    __shared__ __align__(16) float s_v[kBatch * VDim];
    __shared__ float s_sc[kBatch * 2];
    __shared__ __align__(16) float s_o[kBatch * VDim];
    __shared__ __align__(16) float s_norm[VDim];
    __shared__ __align__(16) T s_raw[kBatch * 3 * KDim];

    const uint64_t v_head = static_cast<uint64_t>(blockIdx.x);
    if (v_head >= num_v_heads) {
        return;
    }
    uint64_t token_offset = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    if (meta.use_device != 0) {
        SeqLaunchMetadata smeta = meta;
        smeta.seq_index = static_cast<uint64_t>(blockIdx.y);
        resolve_seq_launch_metadata(smeta, &token_offset, &seq_len, &slot);
    } else {
        token_offset = meta.token_offset;
        seq_len = meta.seq_len;
        slot = meta.slot;
    }
    if (seq_len == 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_in_warp = lane & 7;
    const int row_group = lane >> 3;
    const uint64_t v_col =
        static_cast<uint64_t>(warp) * 8ull + static_cast<uint64_t>(col_in_warp);
    const int row_base = row_group * 32;
    const uint64_t gqa_ratio = num_v_heads / num_k_heads;
    const uint64_t k_head = v_head / gqa_ratio;
    const uint64_t q_dim = num_k_heads * static_cast<uint64_t>(KDim);
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(VDim);
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const uint64_t q_ch_base = k_head * static_cast<uint64_t>(KDim);
    const uint64_t k_ch_base = q_dim + q_ch_base;
    const uint64_t v_ch_base =
        2ull * q_dim + v_head * static_cast<uint64_t>(VDim);
    const uint64_t state_head_off =
        (slot * num_v_heads + v_head) *
        static_cast<uint64_t>(KDim) * static_cast<uint64_t>(VDim);
    const float inv_sqrt_k = 0.08838834764831844f;
    const float inv_v_dim = 1.0f / static_cast<float>(VDim);

    if (tid < VDim) {
        s_norm[tid] = to_float(norm_weight[tid]);
    }
    unsigned long long st2[16];
    gdn_state_load_packed(ssm_state, state_head_off, row_base, v_col, st2);

    bool is_q = false;
    bool is_k = false;
    uint64_t ch = 0;
    int ch_local = 0;
    float cw0 = 0.0f;
    float cw1 = 0.0f;
    float cw2 = 0.0f;
    float cw3 = 0.0f;
    float ch0 = 0.0f;
    float ch1 = 0.0f;
    float ch2 = 0.0f;
    if (tid < 3 * KDim) {
        is_q = tid < KDim;
        is_k = !is_q && tid < 2 * KDim;
        ch_local = tid - (is_q ? 0 : (is_k ? KDim : 2 * KDim));
        ch = is_q ? q_ch_base + ch_local
                  : (is_k ? k_ch_base + ch_local : v_ch_base + ch_local);
        cw0 = to_float(conv_weight[ch * 4ull + 0ull]);
        cw1 = to_float(conv_weight[ch * 4ull + 1ull]);
        cw2 = to_float(conv_weight[ch * 4ull + 2ull]);
        cw3 = to_float(conv_weight[ch * 4ull + 3ull]);
        const uint64_t hist = (slot * conv_dim + ch) * 3ull;
        ch0 = to_float(conv_state_ro[hist + 0ull]);
        ch1 = to_float(conv_state_ro[hist + 1ull]);
        ch2 = to_float(conv_state_ro[hist + 2ull]);
    }
    float neg_exp_a = 0.0f;
    float dt_b = 0.0f;
    if (tid >= 480 && tid < 480 + kBatch) {
        neg_exp_a = -expf(a_log[v_head]);
        dt_b = dt_bias[v_head];
    }
    constexpr int kRawChunkElems = static_cast<int>(16u / sizeof(T));
    constexpr int kRawChunksPerSeg = KDim / kRawChunkElems;
    constexpr int kRawChunksPerTok = 3 * kRawChunksPerSeg;
    auto issue_raw = [&](uint64_t batch_token_base, int ntok) {
        const int total = ntok * kRawChunksPerTok;
        for (int idx = tid; idx < total; idx += 512) {
            const int t = idx / kRawChunksPerTok;
            const int rem = idx - t * kRawChunksPerTok;
            const int seg = rem / kRawChunksPerSeg;
            const int chunk = rem - seg * kRawChunksPerSeg;
            const uint64_t token =
                batch_token_base + static_cast<uint64_t>(t);
            const uint64_t src_ch =
                (seg == 0 ? q_ch_base
                          : (seg == 1 ? k_ch_base : v_ch_base)) +
                static_cast<uint64_t>(chunk) * kRawChunkElems;
            gdn_fast_cp16(
                &s_raw[t * 3 * KDim + seg * KDim +
                       chunk * kRawChunkElems],
                qkv + token * conv_dim + src_ch);
        }
        gdn_fast_cp_commit();
    };
    const uint64_t num_batches = (seq_len + kBatch - 1) / kBatch;
    {
        const int first_ntok =
            seq_len < kBatch ? static_cast<int>(seq_len) : kBatch;
        issue_raw(token_offset, first_ntok);
        gdn_fast_cp_wait0();
        __syncthreads();
    }
    for (uint64_t batch = 0; batch < num_batches; ++batch) {
        const uint64_t pos_base = batch * kBatch;
        const uint64_t remaining = seq_len - pos_base;
        const int ntok =
            remaining < kBatch ? static_cast<int>(remaining) : kBatch;
        const uint64_t token_base = token_offset + pos_base;
        T zreg[4];
        if (warp < ntok) {
            const uint64_t token = token_base + static_cast<uint64_t>(warp);
            const T* zsrc = z + token * v_total +
                            v_head * static_cast<uint64_t>(VDim) +
                            static_cast<uint64_t>(lane) * 4;
            if constexpr (sizeof(T) == 4) {
                uint32_t z0, z1, z2, z3;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(z0), "=r"(z1), "=r"(z2), "=r"(z3)
                             : "l"(zsrc));
                const uint4 packed = make_uint4(z0, z1, z2, z3);
                memcpy(zreg, &packed, 16);
            } else {
                uint32_t z0, z1;
                asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                             : "=r"(z0), "=r"(z1)
                             : "l"(zsrc));
                const uint2 packed = make_uint2(z0, z1);
                memcpy(zreg, &packed, 8);
            }
        }
        if (tid < 3 * KDim) {
            const int ch_off = (ch_local >> 5) * 36 + (ch_local & 31);
            const int raw_ch = tid;
            auto store_conv = [&](int t, float value) {
                if (is_q) {
                    s_q[t * kQKStride + ch_off] = value;
                } else if (is_k) {
                    s_k[t * kQKStride + ch_off] = value;
                } else {
                    s_v[t * VDim + ch_local] = value;
                }
            };
            if (ntok == kBatch) {
#pragma unroll
                for (int base = 0; base < kBatch; base += 4) {
                    float raw[4];
                    float conv[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        raw[i] = to_float(
                            s_raw[(base + i) * 3 * KDim + raw_ch]);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        conv[i] = fmaf(
                            ch0, cw0,
                            fmaf(ch1, cw1,
                                 fmaf(ch2, cw2, raw[i] * cw3)));
                        ch0 = ch1;
                        ch1 = ch2;
                        ch2 = raw[i];
                    }
                    float value[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        value[i] = gdn_fast_silu(conv[i]);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        store_conv(base + i, value[i]);
                    }
                }
            } else {
                for (int t = 0; t < ntok; ++t) {
                    const float raw =
                        to_float(s_raw[t * 3 * KDim + raw_ch]);
                    const float conv = fmaf(
                        ch0, cw0,
                        fmaf(ch1, cw1, fmaf(ch2, cw2, raw * cw3)));
                    ch0 = ch1;
                    ch1 = ch2;
                    ch2 = raw;
                    store_conv(t, gdn_fast_silu(conv));
                }
            }
        } else if (tid >= 480 && tid < 480 + ntok) {
            const int t = tid - 480;
            const uint64_t token = token_base + static_cast<uint64_t>(t);
            const uint64_t scalar_index = token * num_v_heads + v_head;
            const float a_value = to_float(a[scalar_index]);
            const float b_value = to_float(b[scalar_index]);
            const float softplus = gdn_fast_softplus(a_value + dt_b);
            s_sc[t * 2 + 0] = expf(neg_exp_a * softplus);
            s_sc[t * 2 + 1] = gdn_fast_sigmoid(b_value);
        }
        __syncthreads();
        if (batch + 1 < num_batches) {
            const uint64_t next_pos = (batch + 1) * kBatch;
            const uint64_t next_rem = seq_len - next_pos;
            const int next_ntok = next_rem < kBatch
                                      ? static_cast<int>(next_rem)
                                      : kBatch;
            issue_raw(token_offset + next_pos, next_ntok);
        }
        const int slice_count = ntok * 2;
        for (int slice = warp; slice < slice_count; slice += 16) {
            const int t = slice >> 1;
            const bool norm_k = (slice & 1) != 0;
            float* base = norm_k ? &s_k[t * kQKStride]
                                 : &s_q[t * kQKStride];
            const int row = (lane >> 3) * 32 + (lane & 7) * 4;
            const int off = (row >> 5) * 36 + (row & 31);
            const float4 packed =
                *reinterpret_cast<const float4*>(base + off);
            const float vals[4] = {packed.x, packed.y, packed.z, packed.w};
            float sq = (vals[0] * vals[0] + vals[2] * vals[2]) +
                       (vals[1] * vals[1] + vals[3] * vals[3]);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
            const float scale = norm_k
                                    ? rsqrtf(sq + l2norm_eps)
                                    : rsqrtf(sq + l2norm_eps) * inv_sqrt_k;
            *reinterpret_cast<float4*>(base + off) =
                make_float4(vals[0] * scale, vals[1] * scale,
                            vals[2] * scale, vals[3] * scale);
        }
        __syncthreads();
        for (int t = 0; t < ntok; ++t) {
            const float decay = s_sc[t * 2 + 0];
            const float beta = s_sc[t * 2 + 1];
            const float v_act = s_v[t * VDim + v_col];
            const float* kptr = &s_k[t * kQKStride + row_group * 36];
            const float* qptr = &s_q[t * kQKStride + row_group * 36];
            gdn_state_step_packed(st2, kptr, qptr, decay, beta, v_act,
                                  row_group, &s_o[t * VDim], v_col);
        }
        gdn_fast_cp_wait0();
        __syncthreads();
        if (warp < ntok) {
            const uint64_t token = token_base + static_cast<uint64_t>(warp);
            const float4 o4 = *reinterpret_cast<const float4*>(
                &s_o[warp * VDim + lane * 4]);
            float sq = (o4.x * o4.x + o4.z * o4.z) +
                       (o4.y * o4.y + o4.w * o4.w);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
            const float rstd = rsqrtf(sq * inv_v_dim + rms_eps);
            const float4 nw = *reinterpret_cast<const float4*>(
                &s_norm[lane * 4]);
            const uint64_t out_index =
                token * v_total + v_head * static_cast<uint64_t>(VDim) +
                static_cast<uint64_t>(lane) * 4;
            const T* zrow = zreg;
            const float vals[4] = {o4.x, o4.y, o4.z, o4.w};
            const float nws[4] = {nw.x, nw.y, nw.z, nw.w};
            alignas(16) T res[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float zv = to_float(zrow[j]);
                const float gate = sigmoid_gate != 0
                                       ? gdn_fast_sigmoid(zv)
                                       : gdn_fast_silu(zv);
                store_float(&res[j], (vals[j] * rstd) * nws[j] * gate);
            }
            if constexpr (sizeof(T) == 4) {
                const uint4 packed = *reinterpret_cast<const uint4*>(res);
                *reinterpret_cast<uint4*>(out + out_index) = packed;
            } else {
                const uint2 packed = *reinterpret_cast<const uint2*>(res);
                *reinterpret_cast<uint2*>(out + out_index) = packed;
            }
        }
        __syncthreads();
    }
    gdn_state_store_packed(ssm_state, state_head_off, row_base, v_col, st2);
}

/* Fused small-batch GDN kernel for KDim=VDim=128 and up to 16 tokens per
 * sequence. One block per value head owns 128x128 state in registers using a
 * lane-per-column layout (16 warps, each lane holds 32 key rows for one value
 * column), computes the depthwise convolution and L2 normalization for the
 * head's q/k/v slices in shared memory, runs the per-token recurrence with
 * warp-shuffle reductions instead of block barriers, and finishes with a
 * warp-per-token gated RMSNorm epilogue.  The convolution history update is
 * fused into phase 1 (q/k slices written by the first value-head block of each
 * key head so duplicated q/k blocks never race on the history). */
constexpr uint64_t kGdnFusedLaneMaxTokens = 16;

template <typename T, bool kStateOut>
__global__ __launch_bounds__(512, 1) void gdn_fused_lane_kernel(
    const T* __restrict__ qkv,
    const T* __restrict__ z,
    const T* __restrict__ b,
    const T* __restrict__ a,
    const T* __restrict__ conv_weight,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const T* __restrict__ norm_weight,
    const T* __restrict__ conv_state_in,
    const float* __restrict__ ssm_state_in,
    T* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    T* __restrict__ out,
    SeqLaunchMetadata meta,
    uint64_t num_k_heads,
    uint64_t num_v_heads,
    float rms_eps,
    float l2norm_eps,
    int sigmoid_gate) {
    constexpr int KDim = 128;
    constexpr int VDim = 128;
    constexpr int kMaxT = static_cast<int>(kGdnFusedLaneMaxTokens);
    constexpr int kQKStride = 144; /* 4 x 36 floats: row groups offset by 4 banks */
    __shared__ __align__(16) float s_q[kMaxT * kQKStride];
    __shared__ __align__(16) float s_k[kMaxT * kQKStride];
    __shared__ __align__(16) float s_v[kMaxT * VDim];
    __shared__ __align__(16) float s_o[kMaxT * VDim];
    __shared__ float s_scalar[kMaxT * 2];
    __shared__ __align__(16) float s_norm[VDim];

    const uint64_t v_head = static_cast<uint64_t>(blockIdx.x);
    if (v_head >= num_v_heads) {
        return;
    }
    uint64_t token_offset = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    if (meta.use_device != 0) {
        SeqLaunchMetadata smeta = meta;
        smeta.seq_index = static_cast<uint64_t>(blockIdx.y);
        resolve_seq_launch_metadata(smeta, &token_offset, &seq_len, &slot);
    } else {
        token_offset = meta.token_offset;
        seq_len = meta.seq_len;
        slot = meta.slot;
    }
    if (seq_len == 0) {
        return;
    }
    const uint64_t ntok =
        seq_len > kGdnFusedLaneMaxTokens ? kGdnFusedLaneMaxTokens : seq_len;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_in_warp = lane & 7;
    const int row_group = lane >> 3;
    const uint64_t v_col =
        static_cast<uint64_t>(warp) * 8ull + static_cast<uint64_t>(col_in_warp);
    const int row_base = row_group * 32;
    const uint64_t gqa_ratio = num_v_heads / num_k_heads;
    const uint64_t k_head = v_head / gqa_ratio;
    const uint64_t q_dim = num_k_heads * static_cast<uint64_t>(KDim);
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(VDim);
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const uint64_t q_ch_base = k_head * static_cast<uint64_t>(KDim);
    const uint64_t k_ch_base = q_dim + q_ch_base;
    const uint64_t v_ch_base =
        2ull * q_dim + v_head * static_cast<uint64_t>(VDim);
    const uint64_t state_head_off =
        (slot * num_v_heads + v_head) *
        static_cast<uint64_t>(KDim) * static_cast<uint64_t>(VDim);
    const float inv_sqrt_k = 0.08838834764831844f;
    const float inv_v_dim = 1.0f / static_cast<float>(VDim);

    if (tid < VDim) {
        s_norm[tid] = to_float(norm_weight[tid]);
    }
    unsigned long long st2[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint64_t off0 =
            state_head_off +
            static_cast<uint64_t>(row_base + 2 * j) * VDim + v_col;
        const uint64_t off1 =
            state_head_off +
            static_cast<uint64_t>(row_base + 2 * j + 1) * VDim + v_col;
        float a;
        float b;
        if constexpr (kStateOut) {
            a = __ldg(ssm_state_in + off0);
            b = __ldg(ssm_state_in + off1);
        } else {
            a = __ldg(ssm_state + off0);
            b = __ldg(ssm_state + off1);
        }
        st2[j] = gdn_pack_f32x2(a, b);
    }

    /* Phase 1: convolution for this v-head block's q/k/v channel slices. */
    if (tid < 3 * KDim) {
        const bool is_q = tid < KDim;
        const bool is_k = !is_q && tid < 2 * KDim;
        const int ch_local = tid - (is_q ? 0 : (is_k ? KDim : 2 * KDim));
        const uint64_t ch = is_q ? q_ch_base + ch_local
                                 : (is_k ? k_ch_base + ch_local
                                         : v_ch_base + ch_local);
        const float w0 = to_float(conv_weight[ch * 4ull + 0ull]);
        const float w1 = to_float(conv_weight[ch * 4ull + 1ull]);
        const float w2 = to_float(conv_weight[ch * 4ull + 2ull]);
        const float w3 = to_float(conv_weight[ch * 4ull + 3ull]);
        const uint64_t hist = (slot * conv_dim + ch) * 3ull;
        float h0;
        float h1;
        float h2;
        if constexpr (kStateOut) {
            h0 = to_float(conv_state_in[hist + 0ull]);
            h1 = to_float(conv_state_in[hist + 1ull]);
            h2 = to_float(conv_state_in[hist + 2ull]);
        } else {
            h0 = to_float(conv_state[hist + 0ull]);
            h1 = to_float(conv_state[hist + 1ull]);
            h2 = to_float(conv_state[hist + 2ull]);
        }
        const int qk_off =
            ((ch_local >> 5) * 36) + (ch_local & 31);
        for (uint64_t t = 0; t < ntok; ++t) {
            const uint64_t token = token_offset + t;
            const float raw =
                to_float(qkv[token * conv_dim + ch]);
            const float conv = fmaf(
                h0, w0,
                fmaf(h1, w1, fmaf(h2, w2, raw * w3)));
            h0 = h1;
            h1 = h2;
            h2 = raw;
            const float activated = gdn_fast_silu(conv);
            if (is_q) {
                s_q[t * kQKStride + qk_off] = activated;
            } else if (is_k) {
                s_k[t * kQKStride + qk_off] = activated;
            } else {
                s_v[t * VDim + ch_local] = activated;
            }
        }
        /* The shifted history is the new conv_state (same semantics as the
         * tail kernel, including seq_len < 3).  Blocks sharing a key head
         * read identical q/k history; only the first writes it.  In-place
         * updates cannot be written here when sibling v-head blocks of the
         * same key head still read the shared q/k history concurrently:
         * the caller runs the tail update kernel once all blocks finish. */
        const bool in_place_gqa_race = !kStateOut && (gqa_ratio > 1);
        const bool owns_history = !in_place_gqa_race &&
            ((is_q || is_k) ? (v_head == k_head * gqa_ratio) : true);
        if (owns_history) {
            store_float(conv_state + hist + 0ull, h0);
            store_float(conv_state + hist + 1ull, h1);
            store_float(conv_state + hist + 2ull, h2);
        }
    } else if (tid < 3 * KDim + static_cast<int>(ntok)) {
        const uint64_t t = static_cast<uint64_t>(tid - 3 * KDim);
        const uint64_t token = token_offset + t;
        const uint64_t scalar_index = token * num_v_heads + v_head;
        const float a_value = to_float(a[scalar_index]);
        const float b_value = to_float(b[scalar_index]);
        const float neg_exp_a = -expf(a_log[v_head]);
        const float softplus =
            gdn_fast_softplus(a_value + dt_bias[v_head]);
        s_scalar[t * 2 + 0] = expf(neg_exp_a * softplus);
        s_scalar[t * 2 + 1] = gdn_fast_sigmoid(b_value);
    }
    __syncthreads();

    /* Phase 2: L2 normalization of q and k slices (warp per token/slice). */
    const int slice_count = static_cast<int>(ntok) * 2;
    for (int slice = warp; slice < slice_count; slice += 16) {
        const uint64_t t = static_cast<uint64_t>(slice >> 1);
        const bool is_k = (slice & 1) != 0;
        float* base_ptr =
            (is_k ? &s_k[t * kQKStride] : &s_q[t * kQKStride]);
        const int row_off = (lane >> 3) * 36 + (lane & 7) * 4;
        float* ptr = base_ptr + row_off;
        const float4 packed =
            *reinterpret_cast<const float4*>(ptr);
        const float vals[4] = {packed.x, packed.y, packed.z, packed.w};
        float sq = (vals[0] * vals[0] + vals[2] * vals[2]) +
                   (vals[1] * vals[1] + vals[3] * vals[3]);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        const float scale = is_k
                                ? rsqrtf(sq + l2norm_eps)
                                : rsqrtf(sq + l2norm_eps) * inv_sqrt_k;
        *reinterpret_cast<float4*>(ptr) =
            make_float4(vals[0] * scale, vals[1] * scale, vals[2] * scale,
                        vals[3] * scale);
    }
    __syncthreads();

    /* Phase 3: recurrent state update across tokens with warp shuffles. */
    for (uint64_t t = 0; t < ntok; ++t) {
        const float decay = s_scalar[t * 2 + 0];
        const float beta = s_scalar[t * 2 + 1];
        const float v_act = s_v[t * VDim + v_col];
        const float* kptr = &s_k[t * kQKStride + row_group * 36];
        const float* qptr = &s_q[t * kQKStride + row_group * 36];
        gdn_state_step_packed(st2, kptr, qptr, decay, beta, v_act,
                              row_group, &s_o[t * VDim], v_col);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float2 value = gdn_unpack_f32x2(st2[j]);
        ssm_state[state_head_off +
                  static_cast<uint64_t>(row_base + 2 * j) * VDim + v_col] =
            value.x;
        ssm_state[state_head_off +
                  static_cast<uint64_t>(row_base + 2 * j + 1) * VDim +
                  v_col] = value.y;
    }
    __syncthreads();

    /* Phase 4: gated RMSNorm epilogue (warp per token). */
    if (warp < static_cast<int>(ntok)) {
        const uint64_t token = token_offset + static_cast<uint64_t>(warp);
        const float4 o4 = *reinterpret_cast<const float4*>(
            &s_o[static_cast<uint64_t>(warp) * VDim + lane * 4]);
        float sq = (o4.x * o4.x + o4.z * o4.z) +
                   (o4.y * o4.y + o4.w * o4.w);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        const float rstd = rsqrtf(sq * inv_v_dim + rms_eps);
        const float4 nw = *reinterpret_cast<const float4*>(
            &s_norm[lane * 4]);
        const uint64_t out_index =
            token * v_total + v_head * static_cast<uint64_t>(VDim) +
            static_cast<uint64_t>(lane) * 4;
        const T* zrow = z + out_index;
        const float vals[4] = {o4.x, o4.y, o4.z, o4.w};
        const float nws[4] = {nw.x, nw.y, nw.z, nw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float zv = to_float(zrow[j]);
            const float gate = sigmoid_gate != 0
                                   ? gdn_fast_sigmoid(zv)
                                   : gdn_fast_silu(zv);
            store_float(out + out_index + j,
                        (vals[j] * rstd) * nws[j] * gate);
        }
    }
}

template <typename T>
__global__ void gdn_output_epilogue_kernel(
    const float* __restrict__ ws_o_raw,
    const float* __restrict__ ws_partial,
    const T* __restrict__ z,
    const T* __restrict__ norm_weight,
    T* __restrict__ out,
    SeqLaunchMetadata meta,
    uint64_t num_v_heads,
    uint64_t pos_begin,
    uint64_t chunk_tokens,
    uint64_t ws_base,
    float rms_eps,
    int sigmoid_gate) {
    constexpr int VDim = 128;
    __shared__ uint64_t s_meta[3];
    gdn_fast_resolve_meta(meta, s_meta, threadIdx.x);
    const uint64_t token_offset = s_meta[0];
    const uint64_t seq_len = s_meta[1];
    if (seq_len == 0) {
        return;
    }
    uint64_t pos_end = pos_begin + chunk_tokens;
    if (pos_end > seq_len) {
        pos_end = seq_len;
    }
    if (pos_begin >= pos_end) {
        return;
    }
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(VDim);
    const size_t total =
        static_cast<size_t>((pos_end - pos_begin) * v_total);
    const size_t stride =
        static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    const float inv_v_dim = 1.0f / static_cast<float>(VDim);
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t local_tok = static_cast<uint64_t>(index) / v_total;
        const uint64_t rem =
            static_cast<uint64_t>(index) - local_tok * v_total;
        const uint64_t v_head = rem / static_cast<uint64_t>(VDim);
        const uint64_t dim = rem - v_head * static_cast<uint64_t>(VDim);
        const uint64_t token = token_offset + pos_begin + local_tok;
        const uint64_t rel = token - ws_base;
        const uint64_t idx_g = token * v_total + rem;
        const float total_sq =
            ws_partial[rel * num_v_heads + v_head];
        const float rstd = rsqrtf(total_sq * inv_v_dim + rms_eps);
        const float o_value = ws_o_raw[rel * v_total + rem];
        const float z_value = to_float(z[idx_g]);
        const float gate = sigmoid_gate != 0
                               ? gdn_fast_sigmoid(z_value)
                               : gdn_fast_silu(z_value);
        const float nw = to_float(norm_weight[dim]);
        store_float(out + idx_g, (o_value * rstd) * nw * gate);
    }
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

namespace gdn_chunk {
// Chunked GDN prefill for KDim=VDim=128, conv_kernel=4, single sequence.
//
// The chunked delta-rule algorithm (4-tap conv + SiLU + BF16 L2-normalized
// q/k, K K^T / Q K^T MMA, lower-triangular solve, decays, K S / Q S MMA,
// residual solve, output, S = decay S + K^T diag(suffix) Delta) is adapted
// from Basalt src/kernels/cuda/gdn_prompt.cu
// (commit a4cfc94f798402d9895a55a68fdd3fafcc6ec429), Apache-2.0, which in
// turn adapted it from Infernix (Ian Ranson and contributors),
// src/ops/linear_attention/gated_delta_net/chunked/. This Kestrel port keeps
// the Kestrel conv/SiLU/L2norm/gate epilogue semantics and fuses the sequence
// into one block per value head (full 128x128 state in MMA accumulators), so
// no intermediate q/k or control workspace is needed. Approximate __expf and
// __fdividef are used for SiLU/sigmoid in this path; decode and small-T paths
// are unchanged.

constexpr int S = 128;
constexpr int CK = 16;

__device__ __forceinline__ float proto_sigmoid(float value) {
    return __fdividef(1.0f, 1.0f + __expf(-value));
}
__device__ __forceinline__ float proto_silu(float value) {
    return __fdividef(value, 1.0f + __expf(-value));
}
__device__ __forceinline__ float proto_softplus(float value) {
    const float magnitude = fabsf(value);
    return fmaxf(value, 0.0f) + log1pf(expf(-magnitude));
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return bf16x2_pack_bits(__floats2bfloat162_rn(lo, hi));
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1,
                                        unsigned a) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1,
                                        unsigned& r2, unsigned& r3,
                                        unsigned a) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1,
                                          unsigned& r2, unsigned& r3,
                                          unsigned a) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
        "{%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0,
                                         unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0,
                                         unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * S + (col ^ (row * 8));
}
__host__ __device__ constexpr int square_index(int row, int col) {
    return row * CK + (col ^ (((row >> 1) & 3) * 4));
}
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 +
           (col % 2) * 2 + row / 8;
}

__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
        : "=r"(v)
        : "r"(pair));
    return v;
}
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo,
                                               float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410));
    const unsigned high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}
__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k,
                                            int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3],
            smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                       k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key,
                                             int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3],
              smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8,
                                         key + ((lane >> 3) & 1) * 8)));
}
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m,
                                         const float (&x)[4], int lane) {
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4);
    const uint4 a1 =
        *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0),
             __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1),
             __float_as_uint(hi1));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
                     smem_addr(dst)),
                 "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

struct alignas(16) ProtoShared {
    // q/k conv outputs in f32 row-major [token][channel]; after normalization
    // the first 8 KiB is reused for the chunk output rows [token][value].
    float scratch[2 * CK * S];
    float v[CK * S];
    alignas(16) __nv_bfloat16 q[CK * S];
    alignas(16) __nv_bfloat16 k[CK * S];
    alignas(16) float gram[2][CK * CK];
    alignas(16) float lower[CK * CK];
    alignas(16) float solve[CK * CK];
    alignas(16) float mqk[CK * CK];
    alignas(16) float prefix[CK];
    alignas(16) float suffix[CK];
    alignas(16) float beta[CK];
    alignas(16) float prefix_log[CK];
    alignas(16) float norm[S];
};

template <typename T>
__global__ __launch_bounds__(512, 1) void gdn_chunk_prefill_kernel(
    const T* __restrict__ qkv, const T* __restrict__ z,
    const T* __restrict__ b, const T* __restrict__ a,
    const T* __restrict__ conv_weight, const float* __restrict__ dt_bias,
    const float* __restrict__ a_log, const T* __restrict__ norm_weight,
    const T* __restrict__ conv_state_ro, float* __restrict__ ssm_state,
    T* __restrict__ out, SeqLaunchMetadata meta, uint64_t num_k_heads,
    uint64_t num_v_heads, float rms_eps, float l2norm_eps,
    int sigmoid_gate, unsigned long long* __restrict__ timing) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    ProtoShared& sm = *reinterpret_cast<ProtoShared*>(smem_raw);
    T* s_raw = reinterpret_cast<T*>(smem_raw + sizeof(ProtoShared));
    T* s_z = s_raw + static_cast<size_t>(CK) * 3u * S;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t v_head = static_cast<uint64_t>(blockIdx.x);
    if (v_head >= num_v_heads) {
        return;
    }
    SeqLaunchMetadata resolved = meta;
    if (meta.use_device != 0) {
        resolved.seq_index = static_cast<uint64_t>(blockIdx.y);
    }
    uint64_t token_offset = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    resolve_seq_launch_metadata(resolved, &token_offset, &seq_len, &slot);
    if (seq_len == 0) {
        return;
    }
    const uint64_t gqa_ratio = num_v_heads / num_k_heads;
    const uint64_t k_head = v_head / gqa_ratio;
    const uint64_t q_dim = num_k_heads * static_cast<uint64_t>(S);
    const uint64_t v_total = num_v_heads * static_cast<uint64_t>(S);
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const size_t state_head_off =
        (static_cast<size_t>(slot) * num_v_heads + v_head) *
        static_cast<size_t>(S) * static_cast<size_t>(S);
    const float inv_sqrt_k = 0.08838834764831844f;
    const float inv_v_dim = 1.0f / static_cast<float>(S);

    if (tid < S) {
        sm.norm[tid] = to_float(norm_weight[tid]);
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int v_col = warp * 8 + t * 2;
    float st[8][4];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const size_t row0 =
            state_head_off +
            static_cast<size_t>(m * 16 + g) * static_cast<size_t>(S) +
            static_cast<size_t>(v_col);
        const size_t row1 = row0 + 8 * static_cast<size_t>(S);
        const float2 a0 = *reinterpret_cast<const float2*>(ssm_state + row0);
        const float2 a1 = *reinterpret_cast<const float2*>(ssm_state + row1);
        st[m][0] = a0.x;
        st[m][1] = a0.y;
        st[m][2] = a1.x;
        st[m][3] = a1.y;
    }

    bool is_q = false, is_k = false, is_v = false;
    int ch_local = 0;
    uint64_t ch_global = 0;
    float cw0 = 0.0f, cw1 = 0.0f, cw2 = 0.0f, cw3 = 0.0f;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (tid < 3 * S) {
        if (tid < S) {
            is_q = true;
            ch_local = tid;
            ch_global = k_head * static_cast<uint64_t>(S) +
                        static_cast<uint64_t>(ch_local);
        } else if (tid < 2 * S) {
            is_k = true;
            ch_local = tid - S;
            ch_global = q_dim + k_head * static_cast<uint64_t>(S) +
                        static_cast<uint64_t>(ch_local);
        } else {
            is_v = true;
            ch_local = tid - 2 * S;
            ch_global = 2ull * q_dim + v_head * static_cast<uint64_t>(S) +
                        static_cast<uint64_t>(ch_local);
        }
        cw0 = to_float(conv_weight[ch_global * 4ull + 0ull]);
        cw1 = to_float(conv_weight[ch_global * 4ull + 1ull]);
        cw2 = to_float(conv_weight[ch_global * 4ull + 2ull]);
        cw3 = to_float(conv_weight[ch_global * 4ull + 3ull]);
        const size_t hist = (static_cast<size_t>(slot) * conv_dim +
                             static_cast<size_t>(ch_global)) *
                            3ull;
        h0 = to_float(conv_state_ro[hist + 0ull]);
        h1 = to_float(conv_state_ro[hist + 1ull]);
        h2 = to_float(conv_state_ro[hist + 2ull]);
    }

    const uint64_t q_ch_base = k_head * static_cast<uint64_t>(S);
    const uint64_t k_ch_base = q_dim + q_ch_base;
    const uint64_t v_ch_base =
        2ull * q_dim + v_head * static_cast<uint64_t>(S);
    float neg_exp_a = 0.0f;
    float dt_b = 0.0f;
    if (warp == 12) {
        neg_exp_a = -expf(a_log[v_head]);
        dt_b = dt_bias[v_head];
    }

    auto issue_prefetch = [&](uint64_t base_tok, int z_buf) {
        constexpr int EPC = static_cast<int>(16u / sizeof(T));
        constexpr int CPS = S / EPC;
        constexpr int CPT = 3 * CPS;
        const int total = CK * CPT;
        for (int idx = tid; idx < total; idx += 512) {
            const int r = idx / CPT;
            const int rem = idx - r * CPT;
            const int seg = rem / CPS;
            const int c = rem - seg * CPS;
            const uint64_t tok = base_tok + static_cast<uint64_t>(r);
            const uint64_t ch =
                (seg == 0 ? q_ch_base : (seg == 1 ? k_ch_base : v_ch_base)) +
                static_cast<uint64_t>(c) * EPC;
            T* dst = s_raw + static_cast<size_t>(r) * (3 * S) + seg * S +
                     c * EPC;
            const T* src =
                qkv + (tok < seq_len ? token_offset + tok : 0ull) * conv_dim +
                ch;
            cp16(dst, src, tok < seq_len ? 16 : 0);
        }
        constexpr int ZTOT = CK * CPS;
        T* z_dst_base = s_z + static_cast<size_t>(z_buf) * CK * S;
        for (int idx = tid; idx < ZTOT; idx += 512) {
            const int r = idx / CPS;
            const int c = idx - r * CPS;
            const uint64_t tok = base_tok + static_cast<uint64_t>(r);
            T* dst = z_dst_base + static_cast<size_t>(r) * S +
                     static_cast<uint64_t>(c) * EPC;
            const T* src =
                z + (tok < seq_len ? token_offset + tok : 0ull) * v_total +
                v_head * static_cast<uint64_t>(S) +
                static_cast<uint64_t>(c) * EPC;
            cp16(dst, src, tok < seq_len ? 16 : 0);
        }
        cp_commit();
    };

    __syncthreads();
    issue_prefetch(0, 0);
    cp_wait0();
    __syncthreads();

    const uint64_t chunks = (seq_len + CK - 1) / CK;
    float* s_o = sm.scratch;
    const bool track = timing != nullptr && blockIdx.x == 0 && blockIdx.y == 0 &&
                       tid == 0;
    unsigned long long phase[8] = {};
    unsigned long long t_prev = 0;
    if (track) {
        t_prev = clock64();
    }
    for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
        const uint64_t base = chunk * static_cast<uint64_t>(CK);
        const bool full = base + static_cast<uint64_t>(CK) <= seq_len;
        const int z_buf = static_cast<int>(chunk & 1ull);

        if (tid < 3 * S) {
            if (full) {
#pragma unroll
                for (int r = 0; r < CK; ++r) {
                    const uint64_t token = base + static_cast<uint64_t>(r);
                    const float raw = to_float(s_raw[r * (3 * S) + tid]);
                    const float conv = fmaf(
                        h0, cw0, fmaf(h1, cw1, fmaf(h2, cw2, raw * cw3)));
                    h0 = h1;
                    h1 = h2;
                    h2 = raw;
                    const float val = proto_silu(conv);
                    if (is_q) {
                        sm.scratch[r * S + ch_local] = val;
                    } else if (is_k) {
                        sm.scratch[CK * S + r * S + ch_local] = val;
                    } else {
                        sm.v[r * S + ch_local] = val;
                    }
                }
            } else {
                for (int r = 0; r < CK; ++r) {
                    const uint64_t token = base + static_cast<uint64_t>(r);
                    const bool live = token < seq_len;
                    const float raw =
                        live ? to_float(s_raw[r * (3 * S) + tid]) : 0.0f;
                    const float conv = fmaf(
                        h0, cw0, fmaf(h1, cw1, fmaf(h2, cw2, raw * cw3)));
                    h0 = h1;
                    h1 = h2;
                    h2 = raw;
                    const float val = live ? proto_silu(conv) : 0.0f;
                    if (is_q) {
                        sm.scratch[r * S + ch_local] = val;
                    } else if (is_k) {
                        sm.scratch[CK * S + r * S + ch_local] = val;
                    } else {
                        sm.v[r * S + ch_local] = val;
                    }
                }
            }
        } else if (warp == 12) {
            const int i = lane & 15;
            const uint64_t token = base + static_cast<uint64_t>(i);
            float gate_log = 0.0f;
            float beta = 0.0f;
            if (token < seq_len) {
                const size_t idx =
                    (token_offset + token) * num_v_heads + v_head;
                const float a_value = to_float(a[idx]);
                const float b_value = to_float(b[idx]);
                gate_log = neg_exp_a * proto_softplus(a_value + dt_b);
                beta = proto_sigmoid(b_value);
            }
            float sum = gate_log;
#pragma unroll
            for (int offset = 1; offset < CK; offset <<= 1) {
                const float prev =
                    __shfl_up_sync(0xffffffffu, sum, offset, CK);
                if (i >= offset) {
                    sum += prev;
                }
            }
            const float last =
                __shfl_sync(0xffffffffu, sum, CK - 1, CK);
            if (lane < CK) {
                sm.prefix_log[lane] = sum;
                sm.prefix[lane] = expf(sum);
                sm.suffix[lane] = expf(last - sum);
                sm.beta[lane] = beta;
            }
        }
        __syncthreads();
        if (track) { unsigned long long c = clock64(); phase[0] += c - t_prev; t_prev = c; }
        if (base + static_cast<uint64_t>(CK) < seq_len) {
            issue_prefetch(base + static_cast<uint64_t>(CK), z_buf ^ 1);
        }

        // Normalize q/k rows (warp per row, two passes over 32 rows).
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int slice = warp + pass * 16;
            const bool is_k_row = slice >= CK;
            const int row = slice & (CK - 1);
            const float* src =
                sm.scratch + (is_k_row ? CK * S : 0) + row * S;
            const float4 packed =
                *reinterpret_cast<const float4*>(src + lane * 4);
            float sq = (packed.x * packed.x + packed.z * packed.z) +
                       (packed.y * packed.y + packed.w * packed.w);
            sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            const float scale =
                rsqrtf(sq + l2norm_eps) * (is_k_row ? 1.0f : inv_sqrt_k);
            const int off = vector_index(row, lane * 4);
            __nv_bfloat16* dst =
                (is_k_row ? sm.k : sm.q) + off;
            const __nv_bfloat162 p01 = __floats2bfloat162_rn(
                packed.x * scale, packed.y * scale);
            const __nv_bfloat162 p23 = __floats2bfloat162_rn(
                packed.z * scale, packed.w * scale);
            uint2 out2;
            out2.x = bf16x2_pack_bits(p01);
            out2.y = bf16x2_pack_bits(p23);
            *reinterpret_cast<uint2*>(dst) = out2;
        }
        __syncthreads();
        if (track) { unsigned long long c = clock64(); phase[1] += c - t_prev; t_prev = c; }

        // K K^T (warp 0) and Q K^T (warp 1) from the BF16 q/k.
        if (tid < 64) {
            const __nv_bfloat16* aa = tid < 32 ? sm.k : sm.q;
            float acc[2][4] = {};
#pragma unroll
            for (int off = 0; off < S; off += 16) {
                unsigned af[4];
                ldsm_x4(af[0], af[1], af[2], af[3],
                        smem_addr(aa + vector_index(
                                           (lane & 7) +
                                               ((lane >> 3) & 1) * 8,
                                           off + (lane >> 4) * 8)));
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    unsigned bf[2];
                    ldsm_x2(bf[0], bf[1],
                            smem_addr(sm.k +
                                      vector_index(
                                          n * 8 + (lane & 7),
                                          off + ((lane >> 3) & 1) * 8)));
                    mma_bf16(acc[n], af[0], af[1], af[2], af[3], bf[0],
                             bf[1]);
                }
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = lane / 4 + (i / 2) * 8;
                    const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                    sm.gram[warp][r * CK + c] = acc[n][i];
                }
            }
        }
        __syncthreads();
        if (track) { unsigned long long c = clock64(); phase[2] += c - t_prev; t_prev = c; }

        if (tid < CK * CK) {
            const int r = tid / CK;
            const int c = tid % CK;
            const float decay =
                r >= c ? expf(sm.prefix_log[r] - sm.prefix_log[c])
                       : 0.0f;
            const float kk =
                r >= c ? sm.gram[0][tid] * decay : 0.0f;
            sm.lower[tid] = r > c ? sm.beta[r] * kk : 0.0f;
            sm.mqk[fragment_index(r, c)] =
                r >= c ? sm.gram[1][tid] * decay : 0.0f;
        }
        __syncthreads();
        if (track) { unsigned long long c = clock64(); phase[3] += c - t_prev; t_prev = c; }

        // Forward substitution for (I + L)^-1, one column per lane,
        // column kept in registers; write (I+L)^-1 diag(beta) directly in
        // the TF32 fragment layout the recurrence reads.
        if (warp == 0) {
            const int c = lane & 15;
            float col[CK];
#pragma unroll
            for (int r = 0; r < CK; ++r) {
                float v = r == c ? 1.0f : 0.0f;
#pragma unroll
                for (int j = 0; j < r; ++j) {
                    v = fmaf(-sm.lower[r * CK + j], col[j], v);
                }
                col[r] = v;
                if (lane < 16) {
                    sm.solve[fragment_index(r, c)] = v * sm.beta[c];
                }
            }
        }
        __syncthreads();
        if (track) { unsigned long long c = clock64(); phase[4] += c - t_prev; t_prev = c; }

        // Recurrence for this chunk: each warp owns 8 value columns.
        {
            const int col = warp * 8 + t * 2;
            float hist_acc[4] = {};
            float pred[4] = {};
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                unsigned ka[4], qa[4];
                load_bf16_a(sm.k, m * 16, lane, ka);
                load_bf16_a(sm.q, m * 16, lane, qa);
                const unsigned b0 =
                    movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
                const unsigned b1 =
                    movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
                mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
                mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
            }
            const float2 v0 =
                *reinterpret_cast<const float2*>(&sm.v[g * S + col]);
            const float2 v1 =
                *reinterpret_cast<const float2*>(&sm.v[(g + 8) * S + col]);
            const float prefix0 = sm.prefix[g];
            const float prefix1 = sm.prefix[g + 8];
            const float r[4] = {
                v0.x - prefix0 * pred[0], v0.y - prefix0 * pred[1],
                v1.x - prefix1 * pred[2], v1.y - prefix1 * pred[3]};
            float d[4] = {};
            matrix_x(d, sm.solve, r, lane);
            hist_acc[0] *= prefix0;
            hist_acc[1] *= prefix0;
            hist_acc[2] *= prefix1;
            hist_acc[3] *= prefix1;
            matrix_x(hist_acc, sm.mqk, d, lane);
            *reinterpret_cast<float2*>(&s_o[g * S + col]) =
                make_float2(hist_acc[0], hist_acc[1]);
            *reinterpret_cast<float2*>(&s_o[(g + 8) * S + col]) =
                make_float2(hist_acc[2], hist_acc[3]);
            const unsigned db0 = movmatrix_t(pack_bf16x2(
                d[0] * sm.suffix[g], d[1] * sm.suffix[g]));
            const unsigned db1 = movmatrix_t(pack_bf16x2(
                d[2] * sm.suffix[g + 8], d[3] * sm.suffix[g + 8]));
            const float decay = sm.prefix[CK - 1];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                st[m][0] *= decay;
                st[m][1] *= decay;
                st[m][2] *= decay;
                st[m][3] *= decay;
                unsigned af[4];
                load_bf16_at(sm.k, m * 16, lane, af);
                mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
            }
        }
        __syncthreads();
        if (track) { unsigned long long c = clock64(); phase[5] += c - t_prev; t_prev = c; }

        // Gated RMSNorm epilogue, warp per token (same layout as Kestrel's
        // fused prefill kernel).
        if (warp < CK) {
            const uint64_t token = base + static_cast<uint64_t>(warp);
            if (token < seq_len) {
                const float4 o4 = *reinterpret_cast<const float4*>(
                    &s_o[warp * S + lane * 4]);
                float sq = (o4.x * o4.x + o4.z * o4.z) +
                           (o4.y * o4.y + o4.w * o4.w);
                sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                sq += __shfl_xor_sync(0xffffffffu, sq, 8);
                sq += __shfl_xor_sync(0xffffffffu, sq, 4);
                sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                const float rstd = rsqrtf(sq * inv_v_dim + rms_eps);
                const float4 nw =
                    *reinterpret_cast<const float4*>(&sm.norm[lane * 4]);
                const uint64_t out_index =
                    (token_offset + token) * v_total +
                    v_head * static_cast<uint64_t>(S) +
                    static_cast<uint64_t>(lane) * 4;
                const float vals[4] = {o4.x, o4.y, o4.z, o4.w};
                const float nws[4] = {nw.x, nw.y, nw.z, nw.w};
                const T* zrow =
                    s_z + static_cast<size_t>(z_buf) * CK * S +
                    static_cast<size_t>(warp) * S + lane * 4;
                alignas(16) T res[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float zv = to_float(zrow[j]);
                    const float gate = sigmoid_gate != 0
                                           ? proto_sigmoid(zv)
                                           : proto_silu(zv);
                    store_float(&res[j], (vals[j] * rstd) * nws[j] * gate);
                }
                if constexpr (sizeof(T) == 4) {
                    const uint4 packed =
                        *reinterpret_cast<const uint4*>(res);
                    *reinterpret_cast<uint4*>(out + out_index) = packed;
                } else {
                    const uint2 packed = *reinterpret_cast<const uint2*>(res);
                    *reinterpret_cast<uint2*>(out + out_index) = packed;
                }
            }
        }
        cp_wait0();
        __syncthreads();
        if (track) { unsigned long long c = clock64(); phase[6] += c - t_prev; t_prev = c; }
    }
    if (track) {
#pragma unroll
        for (int i = 0; i < 8; ++i) timing[i] = phase[i];
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const size_t row0 =
            state_head_off +
            static_cast<size_t>(m * 16 + g) * static_cast<size_t>(S) +
            static_cast<size_t>(v_col);
        const size_t row1 = row0 + 8 * static_cast<size_t>(S);
        *reinterpret_cast<float2*>(ssm_state + row0) =
            make_float2(st[m][0], st[m][1]);
        *reinterpret_cast<float2*>(ssm_state + row1) =
            make_float2(st[m][2], st[m][3]);
    }
}



template <typename T>
KestrelStatus launch_gdn_chunk_multi(
    const T* qkv, const T* z, const T* b, const T* a, const T* conv_weight,
    const float* dt_bias, const float* a_log, const T* norm_weight, T* out,
    T* conv_state, float* ssm_state, const uint32_t* seq_slots,
    const uint32_t* query_lens, int metadata_on_device, uint64_t tokens,
    uint64_t num_k_heads, uint64_t num_v_heads, uint64_t num_seqs,
    float rms_eps, float l2norm_eps, int sigmoid_gate,
    cudaStream_t stream) {
    const bool device_meta = metadata_on_device != 0;
    SeqLaunchMetadata meta{};
    if (device_meta) {
        meta.use_device = 1;
        meta.query_lens_device = query_lens;
        meta.seq_slots_device = seq_slots;
        meta.seq_index = 0;
    } else {
        meta.use_device = 0;
        meta.token_offset = 0;
        meta.seq_len = tokens;
        meta.slot = seq_slots[0];
    }
    const size_t shared_bytes =
        sizeof(ProtoShared) + static_cast<size_t>(CK * 5 * S) * sizeof(T);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    static thread_local DynamicSharedKernelCache shared_cache{};
    KestrelStatus status = ensure_kernel_dynamic_shared(
        reinterpret_cast<const void*>(gdn_chunk_prefill_kernel<T>),
        shared_bytes, max_shared, &shared_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t grid_seqs = device_meta ? num_seqs : 1ull;
    const dim3 grid(static_cast<unsigned>(num_v_heads),
                    static_cast<unsigned>(grid_seqs));
    uint64_t host_offset = 0;
    const uint64_t launches = device_meta ? 1ull : num_seqs;
    for (uint64_t launch = 0; launch < launches; ++launch) {
        if (!device_meta) {
            const uint64_t seq_len = query_lens[launch];
            meta.use_device = 0;
            meta.token_offset = host_offset;
            meta.seq_len = seq_len;
            meta.slot = seq_slots[launch];
            host_offset += seq_len;
            if (seq_len == 0) {
                continue;
            }
        }
        gdn_chunk_prefill_kernel<T><<<grid, 512, shared_bytes, stream>>>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight,
            conv_state, ssm_state, out, meta, num_k_heads, num_v_heads,
            rms_eps, l2norm_eps, sigmoid_gate, nullptr);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    const uint64_t q_dim = num_k_heads * 128ull;
    const uint64_t v_total = num_v_heads * 128ull;
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const unsigned conv_blocks =
        grid_stride_blocks(static_cast<size_t>(conv_dim));
    if (!device_meta) {
        host_offset = 0;
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const uint64_t seq_len = query_lens[seq];
            SeqLaunchMetadata smeta{};
            smeta.use_device = 0;
            smeta.token_offset = host_offset;
            smeta.seq_len = seq_len;
            smeta.slot = seq_slots[seq];
            host_offset += seq_len;
            if (seq_len == 0) {
                continue;
            }
            gdn_update_conv_state_fast_kernel<T>
                <<<conv_blocks, 256, 0, stream>>>(qkv, conv_state, smeta,
                                                  conv_dim);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        return KESTREL_OK;
    }
    for (uint64_t seq = 0; seq < num_seqs; ++seq) {
        SeqLaunchMetadata smeta{};
        smeta.use_device = 1;
        smeta.query_lens_device = query_lens;
        smeta.seq_slots_device = seq_slots;
        smeta.seq_index = seq;
        gdn_update_conv_state_fast_kernel<T>
            <<<conv_blocks, 256, 0, stream>>>(qkv, conv_state, smeta, conv_dim);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    return KESTREL_OK;
}

}  // namespace gdn_chunk

template <typename T, bool kStateOut>
KestrelStatus launch_gdn_lane_fused(
    const T* qkv,
    const T* z,
    const T* b,
    const T* a,
    const T* conv_weight,
    const float* dt_bias,
    const float* a_log,
    const T* norm_weight,
    T* out,
    const T* conv_state_in,
    const float* ssm_state_in,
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
    const bool device_meta = metadata_on_device != 0;
    if (device_meta) {
        SeqLaunchMetadata base{};
        base.use_device = 1;
        base.query_lens_device = query_lens;
        base.seq_slots_device = seq_slots;
        base.seq_index = 0;
        const dim3 grid(static_cast<unsigned>(num_v_heads),
                        static_cast<unsigned>(num_seqs));
        gdn_fused_lane_kernel<T, kStateOut><<<grid, 512, 0, stream>>>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight,
            conv_state_in, ssm_state_in, conv_state, ssm_state, out, base,
            num_k_heads, num_v_heads, rms_eps, l2norm_eps, sigmoid_gate);
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        if (!kStateOut && num_v_heads > num_k_heads) {
            const uint64_t q_dim = num_k_heads * 128ull;
            const uint64_t v_total = num_v_heads * 128ull;
            const uint64_t conv_dim = 2ull * q_dim + v_total;
            const unsigned conv_blocks =
                grid_stride_blocks(static_cast<size_t>(conv_dim));
            for (uint64_t seq = 0; seq < num_seqs; ++seq) {
                SeqLaunchMetadata smeta{};
                smeta.use_device = 1;
                smeta.query_lens_device = query_lens;
                smeta.seq_slots_device = seq_slots;
                smeta.seq_index = seq;
                gdn_update_conv_state_fast_kernel<T>
                    <<<conv_blocks, 256, 0, stream>>>(qkv, conv_state, smeta,
                                                      conv_dim);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
            }
        }
        return KESTREL_OK;
    }
    uint64_t token_index = 0;
    for (uint64_t seq = 0; seq < num_seqs; ++seq) {
        const uint64_t slot = seq_slots[seq];
        const uint64_t seq_len = query_lens[seq];
        if (seq_len == 0) {
            continue;
        }
        SeqLaunchMetadata meta{};
        meta.use_device = 0;
        meta.token_offset = token_index;
        meta.seq_len = seq_len;
        meta.slot = slot;
        const dim3 grid(static_cast<unsigned>(num_v_heads));
        gdn_fused_lane_kernel<T, kStateOut><<<grid, 512, 0, stream>>>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight,
            conv_state_in, ssm_state_in, conv_state, ssm_state, out, meta,
            num_k_heads, num_v_heads, rms_eps, l2norm_eps, sigmoid_gate);
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        if (!kStateOut && num_v_heads > num_k_heads) {
            const uint64_t q_dim = num_k_heads * 128ull;
            const uint64_t v_total = num_v_heads * 128ull;
            const uint64_t conv_dim = 2ull * q_dim + v_total;
            const unsigned conv_blocks =
                grid_stride_blocks(static_cast<size_t>(conv_dim));
            gdn_update_conv_state_fast_kernel<T>
                <<<conv_blocks, 256, 0, stream>>>(qkv, conv_state, meta,
                                                  conv_dim);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        token_index += seq_len;
    }
    return KESTREL_OK;
}

template <typename T>
KestrelStatus launch_gdn_prefill_fused(
    const T* qkv,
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
    const uint64_t q_dim = num_k_heads * 128ull;
    const uint64_t v_total = num_v_heads * 128ull;
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const unsigned conv_blocks =
        grid_stride_blocks(static_cast<size_t>(conv_dim));
    const bool device_meta = metadata_on_device != 0;
    if (device_meta) {
        SeqLaunchMetadata base{};
        base.use_device = 1;
        base.query_lens_device = query_lens;
        base.seq_slots_device = seq_slots;
        base.seq_index = 0;
        const dim3 grid(static_cast<unsigned>(num_v_heads),
                        static_cast<unsigned>(num_seqs));
        gdn_prefill_fused_kernel<T><<<grid, 512, 0, stream>>>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight, conv_state,
            ssm_state, out, base, num_k_heads, num_v_heads, rms_eps,
            l2norm_eps, sigmoid_gate);
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            SeqLaunchMetadata smeta{};
            smeta.use_device = 1;
            smeta.query_lens_device = query_lens;
            smeta.seq_slots_device = seq_slots;
            smeta.seq_index = seq;
            gdn_update_conv_state_fast_kernel<T>
                <<<conv_blocks, 256, 0, stream>>>(qkv, conv_state, smeta,
                                                  conv_dim);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        return KESTREL_OK;
    }
    uint64_t token_index = 0;
    for (uint64_t seq = 0; seq < num_seqs; ++seq) {
        const uint64_t slot = seq_slots[seq];
        const uint64_t seq_len = query_lens[seq];
        if (seq_len == 0) {
            continue;
        }
        SeqLaunchMetadata meta{};
        meta.use_device = 0;
        meta.token_offset = token_index;
        meta.seq_len = seq_len;
        meta.slot = slot;
        const dim3 grid(static_cast<unsigned>(num_v_heads));
        gdn_prefill_fused_kernel<T><<<grid, 512, 0, stream>>>(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight, conv_state,
            ssm_state, out, meta, num_k_heads, num_v_heads, rms_eps,
            l2norm_eps, sigmoid_gate);
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        gdn_update_conv_state_fast_kernel<T>
            <<<conv_blocks, 256, 0, stream>>>(qkv, conv_state, meta, conv_dim);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        token_index += seq_len;
    }
    return KESTREL_OK;
}

template <typename T, int HPB>
KestrelStatus launch_gdn_fast_precompute(
    const T* qkv,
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
    uint64_t tokens,
    uint64_t num_k_heads,
    uint64_t num_v_heads,
    uint64_t num_seqs,
    float rms_eps,
    float l2norm_eps,
    int sigmoid_gate,
    float* workspace,
    cudaStream_t stream) {
    constexpr uint64_t kKDim = 128;
    constexpr uint64_t kVDim = 128;
    const uint64_t q_dim = num_k_heads * kKDim;
    const uint64_t v_total = num_v_heads * kVDim;
    const uint64_t conv_dim = 2ull * q_dim + v_total;
    const uint64_t chunk_limit = tokens < kGdnFastChunkTokens
                                     ? tokens
                                     : kGdnFastChunkTokens;
    float* ws_qkv = workspace;
    float* ws_scalar = ws_qkv + chunk_limit * conv_dim;
    float* ws_o_raw = ws_scalar + chunk_limit * 2ull * num_v_heads;
    float* ws_partial = ws_o_raw + chunk_limit * v_total;
    const uint64_t blocks_per_token =
        num_k_heads / static_cast<uint64_t>(HPB) +
        num_v_heads / static_cast<uint64_t>(HPB);
    const unsigned threads = static_cast<unsigned>(kKDim * HPB);
    const bool device_meta = metadata_on_device != 0;
    constexpr uint64_t kBatchTokens = 16;
    const uint64_t batch_shared_bytes =
        2ull * kBatchTokens * (144ull + 144ull + 128ull) * sizeof(float) +
        2ull * kBatchTokens * 2ull * sizeof(float) +
        2ull * kBatchTokens * 128ull * sizeof(T) +
        kBatchTokens * 128ull * sizeof(float) +
        128ull * sizeof(float);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    bool use_batch = num_v_heads > 0 && num_v_heads <= 0x7FFFFFFFull &&
                     batch_shared_bytes <= max_shared;
    static thread_local DynamicSharedKernelCache batch_shared_cache{};
    if (use_batch) {
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(gdn_state_batch_kernel<T>),
            static_cast<size_t>(batch_shared_bytes), max_shared,
            &batch_shared_cache);
        if (shared_status != KESTREL_OK) {
            use_batch = false;
        }
    }
    bool use_multi_pre = true;
    if (device_meta && num_seqs > 1) {
        use_multi_pre = false;
    }
    const uint64_t slices = 2ull * num_k_heads + num_v_heads;
    if (slices == 0 || (slices + 15ull) / 16ull > 65535ull) {
        use_multi_pre = false;
    }
    auto launch_pre = [&](const SeqLaunchMetadata& pmeta,
                          uint64_t chunk_len,
                          uint64_t ws_base) -> KestrelStatus {
        if (use_multi_pre) {
            constexpr uint64_t kPreTokens = 8;
            const uint64_t token_chunks =
                (chunk_len + kPreTokens - 1) / kPreTokens;
            const uint64_t slice_groups = (slices + 15ull) / 16ull;
            if (token_chunks == 0 || token_chunks > 0x7FFFFFFFull ||
                slice_groups == 0 || slice_groups > 65535ull) {
                return KESTREL_ERR_INTERNAL;
            }
            const dim3 grid(static_cast<unsigned>(token_chunks),
                            static_cast<unsigned>(slice_groups));
            gdn_precompute_multi_kernel<T>
                <<<grid, 512, 0, stream>>>(
                    qkv, b, a, conv_weight, dt_bias, a_log, conv_state,
                    ws_qkv, ws_scalar, pmeta, num_k_heads, num_v_heads,
                    chunk_len, ws_base, l2norm_eps);
            return check_kernel_launch();
        }
        const uint64_t grid64 = chunk_len * blocks_per_token;
        if (grid64 == 0 || grid64 > 0x7FFFFFFFull) {
            return KESTREL_ERR_INTERNAL;
        }
        gdn_precompute_kernel<T, HPB>
            <<<static_cast<unsigned>(grid64), threads, 0, stream>>>(
                qkv, b, a, conv_weight, dt_bias, a_log, conv_state, ws_qkv,
                ws_scalar, pmeta, num_k_heads, num_v_heads, num_seqs, ws_base,
                l2norm_eps);
        return check_kernel_launch();
    };
    auto launch_state = [&](const SeqLaunchMetadata& smeta,
                            uint64_t pos_begin,
                            uint64_t chunk_tokens,
                            uint64_t ws_base) -> KestrelStatus {
        const uint64_t blocks = num_v_heads;
        if (blocks == 0 || blocks > 0x7FFFFFFFull) {
            return KESTREL_ERR_INTERNAL;
        }
        if (use_batch) {
            gdn_state_batch_kernel<T>
                <<<static_cast<unsigned>(blocks), 512,
                   static_cast<size_t>(batch_shared_bytes), stream>>>(
                    ws_qkv, ws_scalar, z, norm_weight, out, ssm_state, smeta,
                    num_k_heads, num_v_heads, pos_begin, chunk_tokens,
                    ws_base, rms_eps, sigmoid_gate);
            return check_kernel_launch();
        }
        gdn_state_lane_kernel<T>
            <<<static_cast<unsigned>(blocks), 512, 0, stream>>>(
                ws_qkv, ws_scalar, ws_o_raw, ws_partial, ssm_state, smeta,
                num_k_heads, num_v_heads, pos_begin, chunk_tokens, ws_base);
        return check_kernel_launch();
    };
    auto launch_epilogue = [&](const SeqLaunchMetadata& emeta,
                               uint64_t chunk_len,
                               uint64_t pos_begin,
                               uint64_t ws_base) -> KestrelStatus {
        if (use_batch) {
            (void)emeta;
            (void)chunk_len;
            (void)pos_begin;
            (void)ws_base;
            return KESTREL_OK;
        }
        const uint64_t count = chunk_len * v_total;
        const unsigned blocks =
            grid_stride_blocks(static_cast<size_t>(count));
        gdn_output_epilogue_kernel<T>
            <<<blocks, 256, 0, stream>>>(
                ws_o_raw, ws_partial, z, norm_weight, out, emeta, num_v_heads,
                pos_begin, chunk_len, ws_base, rms_eps, sigmoid_gate);
        return check_kernel_launch();
    };
    if (device_meta) {
        SeqLaunchMetadata base_meta{};
        base_meta.use_device = 1;
        base_meta.query_lens_device = query_lens;
        base_meta.seq_slots_device = seq_slots;
        base_meta.seq_index = 0;
        if (num_seqs == 1) {
            for (uint64_t pos_begin = 0; pos_begin < tokens;
                 pos_begin += kGdnFastChunkTokens) {
                uint64_t chunk_len = tokens - pos_begin;
                if (chunk_len > kGdnFastChunkTokens) {
                    chunk_len = kGdnFastChunkTokens;
                }
                const uint64_t ws_base = pos_begin;
                KestrelStatus status =
                    launch_pre(base_meta, chunk_len, ws_base);
                if (status != KESTREL_OK) {
                    return status;
                }
                status = launch_state(base_meta, pos_begin, chunk_len,
                                      ws_base);
                if (status != KESTREL_OK) {
                    return status;
                }
                status = launch_epilogue(base_meta, chunk_len, pos_begin,
                                         ws_base);
                if (status != KESTREL_OK) {
                    return status;
                }
            }
            const uint64_t conv_blocks64 =
                grid_stride_blocks(static_cast<size_t>(conv_dim));
            gdn_update_conv_state_fast_kernel<T>
                <<<static_cast<unsigned>(conv_blocks64), 256, 0, stream>>>(
                    qkv, conv_state, base_meta, conv_dim);
            return check_kernel_launch();
        }
        KestrelStatus status = launch_pre(base_meta, tokens, 0);
        if (status != KESTREL_OK) {
            return status;
        }
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            SeqLaunchMetadata smeta{};
            smeta.use_device = 1;
            smeta.query_lens_device = query_lens;
            smeta.seq_slots_device = seq_slots;
            smeta.seq_index = seq;
            status = launch_state(smeta, 0, kGdnFastChunkTokens, 0);
            if (status != KESTREL_OK) {
                return status;
            }
            status = launch_epilogue(smeta, kGdnFastChunkTokens, 0, 0);
            if (status != KESTREL_OK) {
                return status;
            }
            const uint64_t conv_blocks64 =
                grid_stride_blocks(static_cast<size_t>(conv_dim));
            gdn_update_conv_state_fast_kernel<T>
                <<<static_cast<unsigned>(conv_blocks64), 256, 0, stream>>>(
                    qkv, conv_state, smeta, conv_dim);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        return KESTREL_OK;
    }
    uint64_t token_index = 0;
    for (uint64_t seq = 0; seq < num_seqs; ++seq) {
        const uint64_t slot = seq_slots[seq];
        const uint64_t seq_len = query_lens[seq];
        if (seq_len == 0) {
            continue;
        }
        for (uint64_t pos_begin = 0; pos_begin < seq_len;
             pos_begin += kGdnFastChunkTokens) {
            uint64_t chunk_len = seq_len - pos_begin;
            if (chunk_len > kGdnFastChunkTokens) {
                chunk_len = kGdnFastChunkTokens;
            }
            const uint64_t ws_base = token_index + pos_begin;
            SeqLaunchMetadata meta{};
            meta.use_device = 0;
            meta.token_offset = token_index;
            meta.seq_len = seq_len;
            meta.slot = slot;
            KestrelStatus status = launch_pre(meta, chunk_len, ws_base);
            if (status != KESTREL_OK) {
                return status;
            }
            status = launch_state(meta, pos_begin, chunk_len, ws_base);
            if (status != KESTREL_OK) {
                return status;
            }
            status = launch_epilogue(meta, chunk_len, pos_begin, ws_base);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        const uint64_t conv_blocks64 =
            grid_stride_blocks(static_cast<size_t>(conv_dim));
        SeqLaunchMetadata cmeta{};
        cmeta.use_device = 0;
        cmeta.token_offset = token_index;
        cmeta.seq_len = seq_len;
        cmeta.slot = slot;
        gdn_update_conv_state_fast_kernel<T>
            <<<static_cast<unsigned>(conv_blocks64), 256, 0, stream>>>(
                qkv, conv_state, cmeta, conv_dim);
        KestrelStatus conv_status = check_kernel_launch();
        if (conv_status != KESTREL_OK) {
            return conv_status;
        }
        token_index += seq_len;
    }
    return KESTREL_OK;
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
                             float* workspace,
                             size_t workspace_floats,
                             cudaStream_t stream) {
    if (!gdn_fast_supported(key_head_dim, value_head_dim, conv_kernel,
                            num_v_heads) ||
        num_k_heads == 0 || num_seqs == 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    bool use_pre = key_head_dim == 128 && value_head_dim == 128 &&
                   workspace != nullptr && tokens > 1 && num_k_heads > 0 &&
                   num_v_heads > 0 &&
                   num_v_heads <=
                       (std::numeric_limits<uint64_t>::max() / 2ull);
    const bool use_lane_fused =
        key_head_dim == 128 && value_head_dim == 128 && tokens > 0 &&
        tokens <= kGdnFusedLaneMaxTokens && num_k_heads > 0 &&
        num_v_heads > 0 && num_v_heads <= 0x7FFFFFFFull &&
        (metadata_on_device == 0 || num_seqs <= 65535u);
    const bool use_prefill_fused =
        key_head_dim == 128 && value_head_dim == 128 &&
        tokens > kGdnFusedLaneMaxTokens && num_k_heads > 0 &&
        num_v_heads > 0 && num_v_heads <= 0x7FFFFFFFull &&
        (metadata_on_device == 0 || num_seqs <= 65535u);
    const bool use_chunk_prefill =
        key_head_dim == 128 && value_head_dim == 128 && conv_kernel == 4 &&
        tokens >= 256 && num_seqs > 0 && num_k_heads > 0 &&
        num_v_heads >= num_k_heads && num_v_heads <= 0x7FFFFFFFull &&
        (num_v_heads % num_k_heads) == 0 &&
        (metadata_on_device == 0 || num_seqs <= 65535u);
    if (use_pre) {
        if (metadata_on_device != 0 && num_seqs > 1 &&
            tokens > kGdnFastChunkTokens) {
            use_pre = false;
        }
        const uint64_t q_dim = num_k_heads * 128ull;
        const uint64_t v_total = num_v_heads * 128ull;
        if (q_dim > std::numeric_limits<uint64_t>::max() - 2ull * q_dim) {
            use_pre = false;
        } else {
            const uint64_t conv_dim = 2ull * q_dim + v_total;
            uint64_t extra = 0;
            if (v_total <=
                std::numeric_limits<uint64_t>::max() - 3ull * num_v_heads) {
                extra = v_total + 3ull * num_v_heads;
            }
            if (conv_dim >
                std::numeric_limits<uint64_t>::max() - extra) {
                use_pre = false;
            } else {
                const uint64_t per = conv_dim + extra;
                const uint64_t chunk_limit =
                    tokens < kGdnFastChunkTokens
                        ? tokens
                        : kGdnFastChunkTokens;
                if (chunk_limit > std::numeric_limits<uint64_t>::max() / per) {
                    use_pre = false;
                } else {
                    const uint64_t pre_need = chunk_limit * per;
                    if (workspace_floats < pre_need) {
                        use_pre = false;
                    }
                    const uint64_t heads = num_k_heads + num_v_heads;
                    if (heads == 0 || chunk_limit > (0x7FFFFFFFull / heads)) {
                        use_pre = false;
                    }
                }
            }
        }
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            if (use_lane_fused) {
                return launch_gdn_lane_fused<float, false>(
                    static_cast<const float*>(qkv),
                    static_cast<const float*>(z),
                    static_cast<const float*>(b),
                    static_cast<const float*>(a),
                    static_cast<const float*>(conv_weight), dt_bias, a_log,
                    static_cast<const float*>(norm_weight),
                    static_cast<float*>(out),
                    nullptr, nullptr,
                    static_cast<float*>(conv_state), ssm_state, seq_slots,
                    query_lens, metadata_on_device, num_k_heads, num_v_heads,
                    num_seqs, rms_eps, l2norm_eps, sigmoid_gate, stream);
            }
            if (use_chunk_prefill) {
                return gdn_chunk::launch_gdn_chunk_multi<float>(
                    static_cast<const float*>(qkv),
                    static_cast<const float*>(z),
                    static_cast<const float*>(b),
                    static_cast<const float*>(a),
                    static_cast<const float*>(conv_weight), dt_bias, a_log,
                    static_cast<const float*>(norm_weight),
                    static_cast<float*>(out),
                    static_cast<float*>(conv_state), ssm_state, seq_slots,
                    query_lens, metadata_on_device, tokens, num_k_heads,
                    num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                    stream);
            }
            if (use_prefill_fused) {
                return launch_gdn_prefill_fused<float>(
                    static_cast<const float*>(qkv),
                    static_cast<const float*>(z),
                    static_cast<const float*>(b),
                    static_cast<const float*>(a),
                    static_cast<const float*>(conv_weight), dt_bias, a_log,
                    static_cast<const float*>(norm_weight),
                    static_cast<float*>(out),
                    static_cast<float*>(conv_state), ssm_state, seq_slots,
                    query_lens, metadata_on_device, num_k_heads, num_v_heads,
                    num_seqs, rms_eps, l2norm_eps, sigmoid_gate, stream);
            }
            if (use_pre) {
                if (tokens >= 64 && (num_k_heads % 4ull) == 0ull &&
                    (num_v_heads % 4ull) == 0ull) {
                    return launch_gdn_fast_precompute<float, 4>(
                        static_cast<const float*>(qkv),
                        static_cast<const float*>(z),
                        static_cast<const float*>(b),
                        static_cast<const float*>(a),
                        static_cast<const float*>(conv_weight), dt_bias,
                        a_log, static_cast<const float*>(norm_weight),
                        static_cast<float*>(out),
                        static_cast<float*>(conv_state), ssm_state,
                        seq_slots, query_lens, metadata_on_device, tokens,
                        num_k_heads, num_v_heads, num_seqs, rms_eps,
                        l2norm_eps, sigmoid_gate, workspace, stream);
                }
                return launch_gdn_fast_precompute<float, 1>(
                    static_cast<const float*>(qkv),
                    static_cast<const float*>(z),
                    static_cast<const float*>(b),
                    static_cast<const float*>(a),
                    static_cast<const float*>(conv_weight), dt_bias,
                    a_log, static_cast<const float*>(norm_weight),
                    static_cast<float*>(out),
                    static_cast<float*>(conv_state), ssm_state,
                    seq_slots, query_lens, metadata_on_device, tokens,
                    num_k_heads, num_v_heads, num_seqs, rms_eps, l2norm_eps,
                    sigmoid_gate, workspace, stream);
            }
            return launch_gdn_fast_dims<float>(
                static_cast<const float*>(qkv),
                static_cast<const float*>(z),
                static_cast<const float*>(b),
                static_cast<const float*>(a),
                static_cast<const float*>(conv_weight), dt_bias, a_log,
                static_cast<const float*>(norm_weight),
                static_cast<float*>(out),
                static_cast<float*>(conv_state), ssm_state, seq_slots,
                query_lens, metadata_on_device, num_k_heads, num_v_heads,
                key_head_dim, value_head_dim, num_seqs, rms_eps, l2norm_eps,
                sigmoid_gate, stream);
        case KESTREL_DTYPE_F16:
            if (use_lane_fused) {
                return launch_gdn_lane_fused<__half, false>(
                    static_cast<const __half*>(qkv),
                    static_cast<const __half*>(z),
                    static_cast<const __half*>(b),
                    static_cast<const __half*>(a),
                    static_cast<const __half*>(conv_weight), dt_bias, a_log,
                    static_cast<const __half*>(norm_weight),
                    static_cast<__half*>(out),
                    nullptr, nullptr,
                    static_cast<__half*>(conv_state), ssm_state, seq_slots,
                    query_lens, metadata_on_device, num_k_heads, num_v_heads,
                    num_seqs, rms_eps, l2norm_eps, sigmoid_gate, stream);
            }
            if (use_chunk_prefill) {
                return gdn_chunk::launch_gdn_chunk_multi<__half>(
                    static_cast<const __half*>(qkv),
                    static_cast<const __half*>(z),
                    static_cast<const __half*>(b),
                    static_cast<const __half*>(a),
                    static_cast<const __half*>(conv_weight), dt_bias, a_log,
                    static_cast<const __half*>(norm_weight),
                    static_cast<__half*>(out),
                    static_cast<__half*>(conv_state), ssm_state, seq_slots,
                    query_lens, metadata_on_device, tokens, num_k_heads,
                    num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                    stream);
            }
            if (use_prefill_fused) {
                return launch_gdn_prefill_fused<__half>(
                    static_cast<const __half*>(qkv),
                    static_cast<const __half*>(z),
                    static_cast<const __half*>(b),
                    static_cast<const __half*>(a),
                    static_cast<const __half*>(conv_weight), dt_bias, a_log,
                    static_cast<const __half*>(norm_weight),
                    static_cast<__half*>(out),
                    static_cast<__half*>(conv_state), ssm_state, seq_slots,
                    query_lens, metadata_on_device, num_k_heads, num_v_heads,
                    num_seqs, rms_eps, l2norm_eps, sigmoid_gate, stream);
            }
            if (use_pre) {
                if (tokens >= 64 && (num_k_heads % 4ull) == 0ull &&
                    (num_v_heads % 4ull) == 0ull) {
                    return launch_gdn_fast_precompute<__half, 4>(
                        static_cast<const __half*>(qkv),
                        static_cast<const __half*>(z),
                        static_cast<const __half*>(b),
                        static_cast<const __half*>(a),
                        static_cast<const __half*>(conv_weight), dt_bias,
                        a_log, static_cast<const __half*>(norm_weight),
                        static_cast<__half*>(out),
                        static_cast<__half*>(conv_state), ssm_state,
                        seq_slots, query_lens, metadata_on_device, tokens,
                        num_k_heads, num_v_heads, num_seqs, rms_eps,
                        l2norm_eps, sigmoid_gate, workspace, stream);
                }
                return launch_gdn_fast_precompute<__half, 1>(
                    static_cast<const __half*>(qkv),
                    static_cast<const __half*>(z),
                    static_cast<const __half*>(b),
                    static_cast<const __half*>(a),
                    static_cast<const __half*>(conv_weight), dt_bias,
                    a_log, static_cast<const __half*>(norm_weight),
                    static_cast<__half*>(out),
                    static_cast<__half*>(conv_state), ssm_state,
                    seq_slots, query_lens, metadata_on_device, tokens,
                    num_k_heads, num_v_heads, num_seqs, rms_eps, l2norm_eps,
                    sigmoid_gate, workspace, stream);
            }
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
                key_head_dim, value_head_dim, num_seqs, rms_eps, l2norm_eps,
                sigmoid_gate, stream);
        case KESTREL_DTYPE_BF16:
            if (use_lane_fused) {
                return launch_gdn_lane_fused<__nv_bfloat16, false>(
                    static_cast<const __nv_bfloat16*>(qkv),
                    static_cast<const __nv_bfloat16*>(z),
                    static_cast<const __nv_bfloat16*>(b),
                    static_cast<const __nv_bfloat16*>(a),
                    static_cast<const __nv_bfloat16*>(conv_weight), dt_bias,
                    a_log, static_cast<const __nv_bfloat16*>(norm_weight),
                    static_cast<__nv_bfloat16*>(out),
                    nullptr, nullptr,
                    static_cast<__nv_bfloat16*>(conv_state), ssm_state,
                    seq_slots, query_lens, metadata_on_device, num_k_heads,
                    num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                    stream);
            }
            if (use_chunk_prefill) {
                return gdn_chunk::launch_gdn_chunk_multi<__nv_bfloat16>(
                    static_cast<const __nv_bfloat16*>(qkv),
                    static_cast<const __nv_bfloat16*>(z),
                    static_cast<const __nv_bfloat16*>(b),
                    static_cast<const __nv_bfloat16*>(a),
                    static_cast<const __nv_bfloat16*>(conv_weight), dt_bias, a_log,
                    static_cast<const __nv_bfloat16*>(norm_weight),
                    static_cast<__nv_bfloat16*>(out),
                    static_cast<__nv_bfloat16*>(conv_state), ssm_state, seq_slots,
                    query_lens, metadata_on_device, tokens, num_k_heads,
                    num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                    stream);
            }
            if (use_prefill_fused) {
                return launch_gdn_prefill_fused<__nv_bfloat16>(
                    static_cast<const __nv_bfloat16*>(qkv),
                    static_cast<const __nv_bfloat16*>(z),
                    static_cast<const __nv_bfloat16*>(b),
                    static_cast<const __nv_bfloat16*>(a),
                    static_cast<const __nv_bfloat16*>(conv_weight), dt_bias,
                    a_log, static_cast<const __nv_bfloat16*>(norm_weight),
                    static_cast<__nv_bfloat16*>(out),
                    static_cast<__nv_bfloat16*>(conv_state), ssm_state,
                    seq_slots, query_lens, metadata_on_device, num_k_heads,
                    num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                    stream);
            }
            if (use_pre) {
                if (tokens >= 64 && (num_k_heads % 4ull) == 0ull &&
                    (num_v_heads % 4ull) == 0ull) {
                    return launch_gdn_fast_precompute<__nv_bfloat16, 4>(
                        static_cast<const __nv_bfloat16*>(qkv),
                        static_cast<const __nv_bfloat16*>(z),
                        static_cast<const __nv_bfloat16*>(b),
                        static_cast<const __nv_bfloat16*>(a),
                        static_cast<const __nv_bfloat16*>(conv_weight), dt_bias,
                        a_log, static_cast<const __nv_bfloat16*>(norm_weight),
                        static_cast<__nv_bfloat16*>(out),
                        static_cast<__nv_bfloat16*>(conv_state), ssm_state,
                        seq_slots, query_lens, metadata_on_device, tokens,
                        num_k_heads, num_v_heads, num_seqs, rms_eps,
                        l2norm_eps, sigmoid_gate, workspace, stream);
                }
                return launch_gdn_fast_precompute<__nv_bfloat16, 1>(
                    static_cast<const __nv_bfloat16*>(qkv),
                    static_cast<const __nv_bfloat16*>(z),
                    static_cast<const __nv_bfloat16*>(b),
                    static_cast<const __nv_bfloat16*>(a),
                    static_cast<const __nv_bfloat16*>(conv_weight), dt_bias,
                    a_log, static_cast<const __nv_bfloat16*>(norm_weight),
                    static_cast<__nv_bfloat16*>(out),
                    static_cast<__nv_bfloat16*>(conv_state), ssm_state,
                    seq_slots, query_lens, metadata_on_device, tokens,
                    num_k_heads, num_v_heads, num_seqs, rms_eps, l2norm_eps,
                    sigmoid_gate, workspace, stream);
            }
            return launch_gdn_fast_dims<__nv_bfloat16>(
                static_cast<const __nv_bfloat16*>(qkv),
                static_cast<const __nv_bfloat16*>(z),
                static_cast<const __nv_bfloat16*>(b),
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(conv_weight), dt_bias, a_log,
                static_cast<const __nv_bfloat16*>(norm_weight),
                static_cast<__nv_bfloat16*>(out),
                static_cast<__nv_bfloat16*>(conv_state), ssm_state, seq_slots,
                query_lens, metadata_on_device, num_k_heads, num_v_heads,
                key_head_dim, value_head_dim, num_seqs, rms_eps, l2norm_eps,
                sigmoid_gate, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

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
    cudaStream_t stream) {
    if (key_head_dim != 128 || value_head_dim != 128 || conv_kernel != 4 ||
        num_k_heads == 0 || num_v_heads == 0 ||
        num_v_heads > 0x7FFFFFFFull || num_seqs == 0 || num_seqs > 65535u ||
        tokens == 0 || tokens > kGdnFusedLaneMaxTokens) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gdn_lane_fused<float, true>(
                static_cast<const float*>(qkv),
                static_cast<const float*>(z),
                static_cast<const float*>(b),
                static_cast<const float*>(a),
                static_cast<const float*>(conv_weight), dt_bias, a_log,
                static_cast<const float*>(norm_weight),
                static_cast<float*>(out),
                static_cast<const float*>(conv_state_in), ssm_state_in,
                static_cast<float*>(conv_state_out), ssm_state_out,
                seq_slots, query_lens, metadata_on_device, num_k_heads,
                num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                stream);
        case KESTREL_DTYPE_F16:
            return launch_gdn_lane_fused<__half, true>(
                static_cast<const __half*>(qkv),
                static_cast<const __half*>(z),
                static_cast<const __half*>(b),
                static_cast<const __half*>(a),
                static_cast<const __half*>(conv_weight), dt_bias, a_log,
                static_cast<const __half*>(norm_weight),
                static_cast<__half*>(out),
                static_cast<const __half*>(conv_state_in), ssm_state_in,
                static_cast<__half*>(conv_state_out), ssm_state_out,
                seq_slots, query_lens, metadata_on_device, num_k_heads,
                num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                stream);
        case KESTREL_DTYPE_BF16:
            return launch_gdn_lane_fused<__nv_bfloat16, true>(
                static_cast<const __nv_bfloat16*>(qkv),
                static_cast<const __nv_bfloat16*>(z),
                static_cast<const __nv_bfloat16*>(b),
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(conv_weight), dt_bias,
                a_log, static_cast<const __nv_bfloat16*>(norm_weight),
                static_cast<__nv_bfloat16*>(out),
                static_cast<const __nv_bfloat16*>(conv_state_in),
                ssm_state_in,
                static_cast<__nv_bfloat16*>(conv_state_out), ssm_state_out,
                seq_slots, query_lens, metadata_on_device, num_k_heads,
                num_v_heads, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

}  // namespace kestrel_nvidia