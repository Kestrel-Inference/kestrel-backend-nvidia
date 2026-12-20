#include "mistral5_kernels.h"

#include "kernels_mistral5_common.cuh"

#include <cuda_runtime.h>

namespace kestrel_nvidia {

namespace {

constexpr int kM5IndexerLogitChunk = 1024;

__device__ __forceinline__ float m5_indexer_score(
    uint32_t dtype,
    const void* k_cache,
    uint64_t slot,
    uint64_t max_context,
    uint64_t candidate,
    uint32_t head_dim,
    const float* q_val,
    const float* w_out,
    uint32_t heads) {
    const uint64_t row_base =
        (slot * max_context + candidate) * head_dim;
    double score = 0.0;
    for (uint32_t head = 0; head < heads; ++head) {
        const float* q_head = q_val + static_cast<uint64_t>(head) * head_dim;
        double dot = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) {
            dot += static_cast<double>(m5_load_f32(
                        dtype, k_cache, row_base + d)) *
                   static_cast<double>(q_head[d]);
        }
        const float dot_f32 = static_cast<float>(dot);
        const float relu = dot_f32 > 0.0f ? dot_f32 : 0.0f;
        score += static_cast<double>(relu) *
                 static_cast<double>(w_out[head]);
    }
    return static_cast<float>(score);
}

__global__ void m5_dsa_indexer_kernel(uint32_t dtype,
                                      const void* hidden,
                                      const void* q_norm_weight,
                                      const void* q_norm_bias,
                                      WeightDesc wq_b,
                                      WeightDesc wk,
                                      WeightDesc weights_proj,
                                      const void* k_norm_weight,
                                      const void* k_norm_bias,
                                      void* k_cache,
                                      const void* positions,
                                      const void* seq_slots,
                                      const void* query_lens,
                                      int32_t* selected_out,
                                      M5IndexerScratch layout,
                                      float* float_workspace,
                                      int32_t* heap_ids_workspace,
                                      uint64_t tokens,
                                      uint64_t num_seqs,
                                      uint64_t num_slots,
                                      uint64_t max_context,
                                      uint64_t hidden_size,
                                      uint32_t heads,
                                      uint32_t head_dim,
                                      uint32_t topk,
                                      float norm_eps,
                                      float q_amax_floor,
                                      float k_amax_floor,
                                      bool fp8_indexer) {
    const uint64_t seq_index = blockIdx.x;
    if (seq_index >= num_seqs) {
        return;
    }
    __shared__ M5SeqInfo shared_info;
    const M5SeqInfo info = m5_resolve_seq_info(
        seq_slots, query_lens, seq_index, tokens, num_slots, &shared_info,
        threadIdx.x);
    if (info.len == 0) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    float* ws = float_workspace + seq_index * layout.per_seq_floats;
    float* qn = ws + layout.qn;
    float* q_raw = ws + layout.q_raw;
    float* k_raw = ws + layout.k_raw;
    float* w_out = ws + layout.w_raw;
    float* k_norm = ws + layout.k_norm;
    float* q_val = ws + layout.q_val;
    int32_t* heap_ids = heap_ids_workspace + seq_index * topk;
    __shared__ double reduce_shared[32];
    __shared__ float logits_shared[kM5IndexerLogitChunk];
    __shared__ float shared_k_scale;
    __shared__ float shared_k_quant_scale;

    const uint64_t q_width =
        static_cast<uint64_t>(heads) * head_dim;
    const double weights_scale_double =
        pow(static_cast<double>(head_dim), -0.5) *
        pow(static_cast<double>(heads), -0.5);
    const float weights_scale = static_cast<float>(weights_scale_double);
    const uint64_t element_size =
        dtype == KESTREL_DTYPE_F32 ? 4ull : 2ull;

    for (uint64_t offset = 0; offset < info.len; ++offset) {
        const uint64_t token = info.start + offset;
        const uint32_t position = m5_load_u32(positions, token);
        if (position >= max_context) {
            continue;
        }
        const uint64_t row_token_base = token * hidden_size;
        const void* x_row = static_cast<const uint8_t*>(hidden) +
                            row_token_base * element_size;

        /* LayerNorm(x, q_norm_w, q_norm_b). */
        double sum_local = 0.0;
        for (uint64_t i = tid; i < hidden_size; i += block_threads) {
            sum_local += static_cast<double>(
                m5_load_f32(dtype, hidden, row_token_base + i));
        }
        const double mean =
            m5_block_reduce_sum_f64(sum_local, tid, block_threads,
                                    reduce_shared) /
            static_cast<double>(hidden_size);
        double var_local = 0.0;
        for (uint64_t i = tid; i < hidden_size; i += block_threads) {
            const double diff =
                static_cast<double>(
                    m5_load_f32(dtype, hidden, row_token_base + i)) -
                mean;
            var_local += diff * diff;
        }
        const double variance =
            m5_block_reduce_sum_f64(var_local, tid, block_threads,
                                    reduce_shared) /
            static_cast<double>(hidden_size);
        const double rstd =
            1.0 / sqrt(variance + static_cast<double>(norm_eps));
        for (uint64_t i = tid; i < hidden_size; i += block_threads) {
            const double x = static_cast<double>(
                m5_load_f32(dtype, hidden, row_token_base + i));
            const double w =
                static_cast<double>(m5_load_f32(dtype, q_norm_weight, i));
            const double b =
                static_cast<double>(m5_load_f32(dtype, q_norm_bias, i));
            qn[i] = static_cast<float>((x - mean) * rstd * w + b);
        }
        __syncthreads();

        /* Projections q_raw, k_raw, w_raw. */
        for (uint64_t row = tid; row < q_width; row += block_threads) {
            q_raw[row] = m5_dot_weight_row_view(
                wq_b, row, hidden_size, qn, KESTREL_DTYPE_F32);
        }
        for (uint64_t row = tid; row < head_dim; row += block_threads) {
            k_raw[row] = m5_dot_weight_row_view(
                wk, row, hidden_size, x_row, dtype);
        }
        for (uint32_t head = tid; head < heads; head += block_threads) {
            w_out[head] = m5_dot_weight_row_view(
                weights_proj, head, hidden_size, x_row, dtype);
        }
        __syncthreads();

        /* LayerNorm(k_raw, k_norm_w, k_norm_b). */
        double k_sum_local = 0.0;
        for (uint32_t d = tid; d < head_dim; d += block_threads) {
            k_sum_local += static_cast<double>(k_raw[d]);
        }
        const double k_mean =
            m5_block_reduce_sum_f64(k_sum_local, tid, block_threads,
                                    reduce_shared) /
            static_cast<double>(head_dim);
        double k_var_local = 0.0;
        for (uint32_t d = tid; d < head_dim; d += block_threads) {
            const double diff = static_cast<double>(k_raw[d]) - k_mean;
            k_var_local += diff * diff;
        }
        const double k_variance =
            m5_block_reduce_sum_f64(k_var_local, tid, block_threads,
                                    reduce_shared) /
            static_cast<double>(head_dim);
        const double k_rstd =
            1.0 / sqrt(k_variance + static_cast<double>(norm_eps));
        for (uint32_t d = tid; d < head_dim; d += block_threads) {
            const double x = static_cast<double>(k_raw[d]);
            const double w =
                static_cast<double>(m5_load_f32(dtype, k_norm_weight, d));
            const double b =
                static_cast<double>(m5_load_f32(dtype, k_norm_bias, d));
            k_norm[d] = static_cast<float>((x - k_mean) * k_rstd * w + b);
        }
        __syncthreads();

        const uint64_t cache_row_base =
            (info.slot * max_context + position) * head_dim;
        if (fp8_indexer) {
            for (uint32_t head = tid; head < heads; head += block_threads) {
                const uint64_t base = static_cast<uint64_t>(head) * head_dim;
                float amax = q_amax_floor;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    const float magnitude = fabsf(q_raw[base + d]);
                    if (magnitude > amax) {
                        amax = magnitude;
                    }
                }
                const float scale = m5_upward_pow2_scale(amax);
                const float quant_scale =
                    scale == 0.0f ? 0.0f : 1.0f / scale;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    const uint8_t encoded =
                        m5_e4m3_encode(q_raw[base + d] * quant_scale);
                    q_val[base + d] = m5_e4m3_decode(encoded);
                }
                w_out[head] = w_out[head] * scale * weights_scale;
            }
            if (tid == 0) {
                float amax = k_amax_floor;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    const float magnitude = fabsf(k_norm[d]);
                    if (magnitude > amax) {
                        amax = magnitude;
                    }
                }
                const float scale = m5_upward_pow2_scale(amax);
                shared_k_scale = scale;
                shared_k_quant_scale =
                    scale == 0.0f ? 0.0f : 1.0f / scale;
            }
            __syncthreads();
            for (uint32_t d = tid; d < head_dim; d += block_threads) {
                const uint8_t encoded =
                    m5_e4m3_encode(k_norm[d] * shared_k_quant_scale);
                const float value =
                    m5_e4m3_decode(encoded) * shared_k_scale;
                m5_store_f32(dtype, k_cache, cache_row_base + d, value);
            }
        } else {
            for (uint64_t index = tid; index < q_width;
                 index += block_threads) {
                q_val[index] = q_raw[index];
            }
            for (uint32_t head = tid; head < heads; head += block_threads) {
                w_out[head] = w_out[head] * weights_scale;
            }
            for (uint32_t d = tid; d < head_dim; d += block_threads) {
                m5_store_f32(dtype, k_cache, cache_row_base + d, k_norm[d]);
            }
        }
        __threadfence_block();
        __syncthreads();

        /* Dense causal candidate logits + exact top-k selection. */
        M5TopKHeap heap{ws + layout.heap_values, heap_ids, 0u, topk};
        const uint64_t candidate_count = static_cast<uint64_t>(position) + 1ull;
        for (uint64_t chunk_start = 0; chunk_start < candidate_count;
             chunk_start += static_cast<uint64_t>(kM5IndexerLogitChunk)) {
            const uint64_t remaining = candidate_count - chunk_start;
            const uint64_t chunk_count =
                remaining < static_cast<uint64_t>(kM5IndexerLogitChunk)
                    ? remaining
                    : static_cast<uint64_t>(kM5IndexerLogitChunk);
            for (uint64_t j = tid; j < chunk_count; j += block_threads) {
                const uint64_t candidate = chunk_start + j;
                logits_shared[j] = m5_indexer_score(
                    dtype, k_cache, info.slot, max_context, candidate,
                    head_dim, q_val, w_out, heads);
            }
            __syncthreads();
            if (tid == 0) {
                for (uint64_t j = 0; j < chunk_count; ++j) {
                    m5_heap_push(&heap, logits_shared[j],
                                 static_cast<int32_t>(chunk_start + j));
                }
            }
            __syncthreads();
        }
        const uint64_t selected_row = token * topk;
        for (uint32_t rank = tid; rank < topk; rank += block_threads) {
            selected_out[selected_row + rank] = -1;
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t count = heap.size;
            for (uint32_t rank = count; rank > 0u; --rank) {
                selected_out[selected_row + (rank - 1u)] =
                    m5_heap_pop_worst(&heap);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float m5_attention_score(
    uint32_t dtype,
    const void* q,
    uint64_t q_row_base,
    const void* k_cache,
    uint64_t k_row_base,
    uint32_t head_dim,
    float softmax_scale) {
    double dot = 0.0;
    for (uint32_t d = 0; d < head_dim; ++d) {
        dot += static_cast<double>(
                   m5_load_f32(dtype, q, q_row_base + d)) *
               static_cast<double>(
                   m5_load_f32(dtype, k_cache, k_row_base + d));
    }
    return static_cast<float>(dot) * softmax_scale;
}

__global__ void m5_dsa_attention_kernel(uint32_t dtype,
                                        const void* q,
                                        const void* k,
                                        const void* v,
                                        void* k_cache,
                                        void* v_cache,
                                        const void* positions,
                                        const void* selected_indices,
                                        bool has_selected,
                                        const void* seq_slots,
                                        const void* query_lens,
                                        void* out,
                                        float* acc_workspace,
                                        int32_t* candidate_workspace,
                                        uint64_t tokens,
                                        uint64_t num_seqs,
                                        uint64_t num_slots,
                                        uint64_t max_context,
                                        uint32_t q_heads,
                                        uint32_t head_dim,
                                        uint32_t selected_width,
                                        float softmax_scale,
                                        float kv_cache_scale_floor,
                                        bool fp8_kv) {
    const uint64_t seq_index = blockIdx.x;
    if (seq_index >= num_seqs) {
        return;
    }
    __shared__ M5SeqInfo shared_info;
    const M5SeqInfo info = m5_resolve_seq_info(
        seq_slots, query_lens, seq_index, tokens, num_slots, &shared_info,
        threadIdx.x);
    if (info.len == 0) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    float* acc = acc_workspace +
                 seq_index * static_cast<uint64_t>(q_heads) * head_dim;
    int32_t* candidates = has_selected
                              ? candidate_workspace +
                                    seq_index * selected_width
                              : nullptr;
    __shared__ int32_t shared_candidate_count;
    const uint64_t cache_stride = max_context * head_dim;
    const uint64_t cache_seq_base = info.slot * cache_stride;

    for (uint64_t offset = 0; offset < info.len; ++offset) {
        const uint64_t token = info.start + offset;
        const uint32_t position = m5_load_u32(positions, token);
        if (position >= max_context) {
            continue;
        }
        const uint64_t cache_row = cache_seq_base +
                                   static_cast<uint64_t>(position) * head_dim;
        const uint64_t kv_row = token * head_dim;
        if (!fp8_kv) {
            for (uint32_t d = tid; d < head_dim; d += block_threads) {
                const float k_value =
                    m5_load_f32(dtype, k, kv_row + d);
                const float v_value =
                    m5_load_f32(dtype, v, kv_row + d);
                m5_store_f32(dtype, k_cache, cache_row + d, k_value);
                m5_store_f32(dtype, v_cache, cache_row + d, v_value);
            }
        } else {
            const uint32_t groups = head_dim / 128u;
            const float amax_floor = 448.0f * kv_cache_scale_floor;
            for (uint32_t group = tid; group < groups;
                 group += block_threads) {
                const uint32_t group_base = group * 128u;
                float k_amax = amax_floor;
                float v_amax = amax_floor;
                for (uint32_t i = 0; i < 128u; ++i) {
                    const float k_value = m5_load_f32(
                        dtype, k, kv_row + group_base + i);
                    const float v_value = m5_load_f32(
                        dtype, v, kv_row + group_base + i);
                    if (fabsf(k_value) > k_amax) {
                        k_amax = fabsf(k_value);
                    }
                    if (fabsf(v_value) > v_amax) {
                        v_amax = fabsf(v_value);
                    }
                }
                const float k_scale = m5_upward_pow2_scale(k_amax);
                const float v_scale = m5_upward_pow2_scale(v_amax);
                const float k_quant_scale =
                    k_scale == 0.0f ? 0.0f : 1.0f / k_scale;
                const float v_quant_scale =
                    v_scale == 0.0f ? 0.0f : 1.0f / v_scale;
                for (uint32_t i = 0; i < 128u; ++i) {
                    const float k_value = m5_load_f32(
                        dtype, k, kv_row + group_base + i);
                    const float v_value = m5_load_f32(
                        dtype, v, kv_row + group_base + i);
                    const uint8_t k_enc =
                        m5_e4m3_encode(k_value * k_quant_scale);
                    const uint8_t v_enc =
                        m5_e4m3_encode(v_value * v_quant_scale);
                    const float k_out =
                        m5_e4m3_decode(k_enc) * k_scale;
                    const float v_out =
                        m5_e4m3_decode(v_enc) * v_scale;
                    m5_store_f32(dtype, k_cache, cache_row + group_base + i,
                                 k_out);
                    m5_store_f32(dtype, v_cache, cache_row + group_base + i,
                                 v_out);
                }
            }
        }
        if (has_selected) {
            if (tid == 0) {
                int32_t count = 0;
                const uint64_t row =
                    token * static_cast<uint64_t>(selected_width);
                for (uint32_t i = 0; i < selected_width; ++i) {
                    const int32_t index =
                        m5_load_i32(selected_indices, row + i);
                    if (index >= 0) {
                        const uint64_t index_u =
                            static_cast<uint64_t>(static_cast<uint32_t>(index));
                        if (index_u <= static_cast<uint64_t>(position) &&
                            index_u < max_context) {
                            candidates[count++] = index;
                        }
                    }
                }
                shared_candidate_count = count;
            }
        }
        __threadfence_block();
        __syncthreads();

        uint64_t candidate_count = 0;
        if (has_selected) {
            candidate_count =
                static_cast<uint64_t>(shared_candidate_count);
        } else {
            candidate_count = static_cast<uint64_t>(position) + 1ull;
        }
        for (uint32_t head = tid; head < q_heads;
             head += block_threads) {
            const uint64_t q_base =
                (token * q_heads + head) * head_dim;
            const uint64_t out_base = q_base;
            float* head_acc = acc + static_cast<uint64_t>(head) * head_dim;
            if (candidate_count == 0ull) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    m5_store_f32(dtype, out, out_base + d, 0.0f);
                }
                continue;
            }
            for (uint32_t d = 0; d < head_dim; ++d) {
                head_acc[d] = 0.0f;
            }
            float max_score = __uint_as_float(0xFF800000u);
            for (uint64_t c = 0; c < candidate_count; ++c) {
                uint64_t candidate = 0;
                if (has_selected) {
                    candidate = static_cast<uint64_t>(
                        static_cast<uint32_t>(candidates[c]));
                } else {
                    candidate = c;
                }
                const uint64_t k_row_base =
                    cache_seq_base + candidate * head_dim;
                const float score = m5_attention_score(
                    dtype, q, q_base, k_cache, k_row_base, head_dim,
                    softmax_scale);
                if (score > max_score) {
                    max_score = score;
                }
            }
            double sum = 0.0;
            for (uint64_t c = 0; c < candidate_count; ++c) {
                uint64_t candidate = 0;
                if (has_selected) {
                    candidate = static_cast<uint64_t>(
                        static_cast<uint32_t>(candidates[c]));
                } else {
                    candidate = c;
                }
                const uint64_t k_row_base =
                    cache_seq_base + candidate * head_dim;
                const float score = m5_attention_score(
                    dtype, q, q_base, k_cache, k_row_base, head_dim,
                    softmax_scale);
                const double weight =
                    exp(static_cast<double>(score) -
                        static_cast<double>(max_score));
                sum += weight;
            }
            if (sum == 0.0) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    m5_store_f32(dtype, out, out_base + d, 0.0f);
                }
                continue;
            }
            for (uint64_t c = 0; c < candidate_count; ++c) {
                uint64_t candidate = 0;
                if (has_selected) {
                    candidate = static_cast<uint64_t>(
                        static_cast<uint32_t>(candidates[c]));
                } else {
                    candidate = c;
                }
                const uint64_t k_row_base =
                    cache_seq_base + candidate * head_dim;
                const uint64_t v_row_base =
                    cache_seq_base + candidate * head_dim;
                const float score = m5_attention_score(
                    dtype, q, q_base, k_cache, k_row_base, head_dim,
                    softmax_scale);
                const double weight_double =
                    exp(static_cast<double>(score) -
                        static_cast<double>(max_score));
                const float weight_f32 =
                    static_cast<float>(weight_double);
                const double probability =
                    static_cast<double>(weight_f32) / sum;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    head_acc[d] = static_cast<float>(
                        static_cast<double>(head_acc[d]) +
                        probability *
                            static_cast<double>(m5_load_f32(
                                dtype, v_cache, v_row_base + d)));
                }
            }
            for (uint32_t d = 0; d < head_dim; ++d) {
                m5_store_f32(dtype, out, out_base + d, head_acc[d]);
            }
        }
        __syncthreads();
    }
}

}  // namespace

KestrelStatus launch_m5_dsa_indexer(
    uint32_t dtype,
    const void* hidden,
    const void* q_norm_weight,
    const void* q_norm_bias,
    const WeightDesc& wq_b,
    const WeightDesc& wk,
    const WeightDesc& weights_proj,
    const void* k_norm_weight,
    const void* k_norm_bias,
    void* k_cache,
    const void* positions,
    const void* seq_slots,
    const void* query_lens,
    int32_t* selected_out,
    const M5IndexerScratch& layout,
    float* float_workspace,
    int32_t* heap_ids_workspace,
    uint64_t tokens,
    uint64_t num_seqs,
    uint64_t num_slots,
    uint64_t max_context,
    uint64_t hidden_size,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t topk,
    float norm_eps,
    float q_amax_floor,
    float k_amax_floor,
    bool fp8_indexer,
    cudaStream_t stream) {
    if (num_seqs == 0) {
        return KESTREL_OK;
    }
    if (num_seqs > 0x7FFFFFFFull || float_workspace == nullptr ||
        heap_ids_workspace == nullptr || seq_slots == nullptr ||
        query_lens == nullptr) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    m5_dsa_indexer_kernel<<<static_cast<unsigned>(num_seqs), 128, 0,
                            stream>>>(
        dtype, hidden, q_norm_weight, q_norm_bias, wq_b, wk, weights_proj,
        k_norm_weight, k_norm_bias, k_cache, positions, seq_slots, query_lens,
        selected_out, layout, float_workspace, heap_ids_workspace, tokens,
        num_seqs, num_slots, max_context, hidden_size, heads, head_dim, topk,
        norm_eps, q_amax_floor, k_amax_floor, fp8_indexer);
    return check_kernel_launch();
}

KestrelStatus launch_m5_dsa_attention(
    uint32_t dtype,
    const void* q,
    const void* k,
    const void* v,
    void* k_cache,
    void* v_cache,
    const void* positions,
    const void* selected_indices,
    bool has_selected,
    const void* seq_slots,
    const void* query_lens,
    void* out,
    uint64_t tokens,
    uint64_t num_seqs,
    uint64_t num_slots,
    uint64_t max_context,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t selected_width,
    float softmax_scale,
    float kv_cache_scale_floor,
    bool fp8_kv,
    float* acc_workspace,
    int32_t* candidate_workspace,
    cudaStream_t stream) {
    if (num_seqs == 0) {
        return KESTREL_OK;
    }
    if (num_seqs > 0x7FFFFFFFull || seq_slots == nullptr ||
        query_lens == nullptr || acc_workspace == nullptr ||
        (has_selected && candidate_workspace == nullptr)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    m5_dsa_attention_kernel<<<static_cast<unsigned>(num_seqs), 128, 0,
                              stream>>>(
        dtype, q, k, v, k_cache, v_cache, positions, selected_indices,
        has_selected, seq_slots, query_lens, out, acc_workspace,
        candidate_workspace, tokens, num_seqs, num_slots, max_context, q_heads,
        head_dim, selected_width, softmax_scale, kv_cache_scale_floor, fp8_kv);
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia