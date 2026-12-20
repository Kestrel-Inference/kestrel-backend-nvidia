#ifndef KESTREL_NVIDIA_MISTRAL5_TYPES_H
#define KESTREL_NVIDIA_MISTRAL5_TYPES_H

#include "types.h"

#include <cstdint>

namespace kestrel_nvidia {

/* Validated per-sequence metadata uploaded to device workspace by the host
 * op before launching a sequence-batched Mistral 5 kernel. */
struct M5SeqInfo {
    uint64_t slot;
    uint64_t start;
    uint64_t len;
};

/* Scratch layout shared between the host op and the MoE kernel. All offsets
 * are in floats. */
struct M5MoeScratch {
    uint64_t logits;      /* E */
    uint64_t keys;        /* E */
    uint64_t scores;      /* E */
    uint64_t heap_values; /* top_k */
    uint64_t heap_ids;    /* top_k */
    uint64_t selected;    /* top_k (uint32 in int32 slot) */
    uint64_t weights;     /* top_k */
    uint64_t latent;      /* L */
    uint64_t acc;         /* L */
    uint64_t mid;         /* max(I, IS) */
    uint64_t normed;      /* L */
    uint64_t routed_out;  /* H */
    uint64_t total;       /* floats per token */
};

inline M5MoeScratch m5_moe_scratch_layout(uint64_t experts,
                                         uint64_t top_k,
                                         uint64_t latent,
                                         uint64_t expert_hidden,
                                         uint64_t shared_hidden,
                                         uint64_t hidden) {
    M5MoeScratch layout{};
    uint64_t offset = 0;
    layout.logits = offset;
    offset += experts;
    layout.keys = offset;
    offset += experts;
    layout.scores = offset;
    offset += experts;
    layout.heap_values = offset;
    offset += top_k;
    layout.heap_ids = offset;
    offset += top_k;
    layout.selected = offset;
    offset += top_k;
    layout.weights = offset;
    offset += top_k;
    layout.latent = offset;
    offset += latent;
    layout.acc = offset;
    offset += latent;
    layout.mid = offset;
    offset += expert_hidden > shared_hidden ? expert_hidden : shared_hidden;
    layout.normed = offset;
    offset += latent;
    layout.routed_out = offset;
    offset += hidden;
    layout.total = offset;
    return layout;
}

/* Scratch layout for latent_moe_route (routing only). Offsets in floats. */
struct M5MoeRouteScratch {
    uint64_t logits;
    uint64_t keys;
    uint64_t scores;
    uint64_t heap_values;
    uint64_t heap_ids;
    uint64_t selected;
    uint64_t total;
};

inline M5MoeRouteScratch m5_moe_route_scratch_layout(uint64_t experts,
                                                     uint64_t top_k) {
    M5MoeRouteScratch layout{};
    uint64_t offset = 0;
    layout.logits = offset;
    offset += experts;
    layout.keys = offset;
    offset += experts;
    layout.scores = offset;
    offset += experts;
    layout.heap_values = offset;
    offset += top_k;
    layout.heap_ids = offset;
    offset += top_k;
    layout.selected = offset;
    offset += top_k;
    layout.total = offset;
    return layout;
}

/* Per-token float scratch layout for latent_moe_cached. */
struct M5MoeCachedScratch {
    uint64_t latent;
    uint64_t acc;
    uint64_t mid;
    uint64_t normed;
    uint64_t routed_out;
    uint64_t total;
};

inline M5MoeCachedScratch m5_moe_cached_scratch_layout(
    uint64_t latent,
    uint64_t expert_hidden,
    uint64_t shared_hidden,
    uint64_t hidden) {
    M5MoeCachedScratch layout{};
    uint64_t offset = 0;
    layout.latent = offset;
    offset += latent;
    layout.acc = offset;
    offset += latent;
    layout.mid = offset;
    offset += expert_hidden > shared_hidden ? expert_hidden : shared_hidden;
    layout.normed = offset;
    offset += latent;
    layout.routed_out = offset;
    offset += hidden;
    layout.total = offset;
    return layout;
}

/* Per-sequence float scratch layout for the DSA indexer kernel. heap ids
 * (int32 per sequence, topk entries) live in a separate region passed as a
 * device pointer. */
struct M5IndexerScratch {
    uint64_t qn;
    uint64_t q_raw;
    uint64_t k_raw;
    uint64_t w_raw;
    uint64_t k_norm;
    uint64_t q_val;
    uint64_t cache_row;
    uint64_t heap_values;
    uint64_t per_seq_floats;
};

inline M5IndexerScratch m5_indexer_scratch_layout(uint64_t hidden,
                                                  uint64_t heads,
                                                  uint64_t head_dim,
                                                  uint64_t topk) {
    M5IndexerScratch layout{};
    uint64_t offset = 0;
    layout.qn = offset;
    offset += hidden;
    layout.q_raw = offset;
    offset += heads * head_dim;
    layout.k_raw = offset;
    offset += head_dim;
    layout.w_raw = offset;
    offset += heads;
    layout.k_norm = offset;
    offset += head_dim;
    layout.q_val = offset;
    offset += heads * head_dim;
    layout.cache_row = offset;
    offset += head_dim;
    layout.heap_values = offset;
    offset += topk;
    /* Keep the following int32 heap-id region 8-byte aligned. */
    if ((offset & 1ull) != 0ull) {
        offset += 1ull;
    }
    layout.per_seq_floats = offset;
    return layout;
}

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_MISTRAL5_TYPES_H */