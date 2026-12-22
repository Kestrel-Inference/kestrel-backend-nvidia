#ifndef KESTREL_DFLASH2_FAST_EXT_V1_H
#define KESTREL_DFLASH2_FAST_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Additive DFlash2 drafter fast-path extension ("dflash2.fast.ops", v1).
 *
 * This table is optional and independent of the original dflash2.ops v1
 * contract. It exposes two device helpers used by the generic DFlash2 draft
 * runtime when the backend can score dynamic context rows directly from the
 * target lm_head table and merge restricted top-k candidates on device.
 */

#define KESTREL_DFLASH2_FAST_EXT_NAME "dflash2.fast.ops"
#define KESTREL_DFLASH2_FAST_EXT_VERSION 1u

/*
 * Optional flags for both ops. Unknown bits (including bit 0) return
 * KESTREL_ERR_INVALID_ARG. With KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED
 * set, the caller asserts that every row id index is in range for its token
 * table and the backend skips device-to-host validation readbacks. Host-side
 * view, dtype, shape, geometry and overlap validation still runs.
 */
#define KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED (1u << 1)
#define KESTREL_DFLASH2_FAST_FLAG_SUPPORTED_MASK \
    (KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED)

/*
 * Selected-row dense GEMM against a prepared weight table. Let M = rows,
 * N = columns, K = table logical columns. M must be in [1, 16]; N > 0; K > 0.
 * table:      prepared logical [V, K] weight (dense or canonical quantized)
 * row_ids:    [N] UINT32 indices into table rows; each id must be < V
 * input:      [M, K] F32/F16/BF16
 * out:        [M, N] same dtype as input; must not overlap input or row_ids
 *
 * Semantics: out[m, n] = sum_{k=0..K-1} input[m, k] *
 * table[row_ids[n], k], accumulated in FP32 in increasing k order. The result
 * is bitwise identical to materializing the selected table rows as dense F32
 * and calling the standard dense GEMM with alpha=1, beta=0 and no bias.
 */
typedef struct KestrelDflash2TableGemmArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelPreparedWeight *table;
    KestrelTensorView row_ids;
    KestrelTensorView input;
    KestrelTensorView out;
    uint32_t rows;
    uint32_t columns;
} KestrelDflash2TableGemmArgs;

/*
 * Restricted-vocabulary top-k merge. Let R = rows, BK = base_k, CK = context_k,
 * TK = top_k. Requirements: R > 0, BK > 0, CK >= 0, TK > 0,
 * BK + CK <= 32, TK <= BK + CK.
 * base_ids:       [R, BK] UINT32 indices into base_tokens
 * base_values:    [R, BK] F32 scores for the base side
 * context_ids:    [R, CK] UINT32 indices into context_tokens (CK may be 0)
 * context_values: [R, CK] F32 scores for the context side
 * base_tokens:    [BV] UINT32 token ids for the base mapping
 * context_tokens: [CV] UINT32 token ids for the context mapping
 * out_ids:        [R, TK] UINT32 merged token ids
 * out_values:     [R, TK] F32 merged scores
 * out_ids and out_values must not overlap each other or any input view.
 *
 * Semantics: for each row, collect BK base entries
 * (base_tokens[base_ids[r, i]], base_values[r, i]) and CK context entries
 * (context_tokens[context_ids[r, j]], context_values[r, j]); order entries by
 * descending F32 total order (the Rust f32::total_cmp order) with ascending
 * token id breaking ties; emit the first TK entries to out_ids/out_values.
 */
typedef struct KestrelDflash2TopkMergeArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView base_ids;
    KestrelTensorView base_values;
    KestrelTensorView context_ids;
    KestrelTensorView context_values;
    KestrelTensorView base_tokens;
    KestrelTensorView context_tokens;
    KestrelTensorView out_ids;
    KestrelTensorView out_values;
    uint32_t rows;
    uint32_t base_k;
    uint32_t context_k;
    uint32_t top_k;
} KestrelDflash2TopkMergeArgs;

/*
 * DFlash2 fast extension v1 ("dflash2.fast.ops", version 1). struct_size must
 * be KESTREL_DFLASH2_FAST_EXT_V1_SIZE and version must be
 * KESTREL_DFLASH2_FAST_EXT_VERSION. Each entry has the core
 * KestrelStatus (*)(KestrelContext *, KestrelStream *, const <Args> *) signature.
 */
#define KESTREL_DFLASH2_FAST_EXT_V1_SIZE 24u
typedef struct KestrelDflash2FastExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*dflash2_table_gemm)(KestrelContext *, KestrelStream *,
                                        const KestrelDflash2TableGemmArgs *);
    KestrelStatus (*dflash2_topk_merge)(KestrelContext *, KestrelStream *,
                                        const KestrelDflash2TopkMergeArgs *);
} KestrelDflash2FastExtensionV1;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_DFLASH2_FAST_EXT_V1_H */