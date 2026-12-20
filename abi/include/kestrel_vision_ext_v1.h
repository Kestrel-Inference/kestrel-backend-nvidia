#ifndef KESTREL_VISION_EXT_V1_H
#define KESTREL_VISION_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Generic vision-tower backend extension contract v1.
 *
 * Query this vtable from the core KestrelBackendApi.query_extension entry point
 * using KESTREL_VISION_EXT_NAME and KESTREL_VISION_EXT_VERSION. The returned
 * KestrelExtensionInfo.vtable points at a matching KestrelVisionApi table that
 * is valid for the plugin lifetime; callers must validate the returned
 * version, table struct_size, abi_major=1 and abi_minor=1 before accessing
 * entries. The extension is vendor/model neutral; model packages query it and
 * pass dense backend tensor views.
 *
 * General argument contract:
 *   - All tensor views are dense row-major views belonging to the same live
 *     context/plugin as the call.
 *   - Compute dtype is the common dtype of the dense activation views and must
 *     be F32, F16 or BF16. A non-float compute view returns
 *     KESTREL_ERR_UNSUPPORTED; mismatched compute dtypes among views of one op
 *     return KESTREL_ERR_INVALID_ARG.
 *   - Auxiliary metadata views use fixed dtypes: INT32 indices/cu_seqlens/grids,
 *     F32 cos/sin tables, UINT8 packed RGB input. Wrong auxiliary dtypes return
 *     KESTREL_ERR_INVALID_ARG.
 *   - Optional views are absent when buffer == NULL (and only where a struct
 *     comment says optional); absent required views return
 *     KESTREL_ERR_INVALID_ARG. A present optional view is validated normally.
 *   - Unknown flag bits return KESTREL_ERR_INVALID_ARG. Args struct_size must be
 *     at least sizeof the struct; plugins may accept larger caller sizes.
 *   - Outputs must not overlap inputs unless a struct comment explicitly
 *     allows an exact alias. Partial overlap returns KESTREL_ERR_INVALID_ARG.
 *   - Intermediate math is FP32 unless noted; the CPU reference plugin
 *     accumulates in FP64 and casts outputs to FP32 before the compute-dtype
 *     store. Outputs are cast to the compute dtype with round-to-nearest-even.
 *   - Ops whose validation reads device metadata on the host (varlen_sdpa
 *     cu_seqlens, spatial_merge grids/cu_seqlens, row_gather indices,
 *     scatter_embed positions) fail closed with KESTREL_ERR_UNSUPPORTED while
 *     the stream is capturing. Malformed metadata returns
 *     KESTREL_ERR_INVALID_ARG. Geometry/alias errors return
 *     KESTREL_ERR_INVALID_ARG; unsupported compute dtypes or geometry limits
 *     return KESTREL_ERR_UNSUPPORTED.
 *
 * KestrelVisionApi v1 layout (80 bytes):
 *   0  uint32_t struct_size  (must be KESTREL_VISION_EXT_V1_SIZE = 80)
 *   4  uint32_t version      (KESTREL_VISION_EXT_VERSION = 1)
 *   8  uint32_t abi_major    (KESTREL_VISION_EXT_ABI_MAJOR = 1)
 *   12 uint32_t abi_minor    (KESTREL_VISION_EXT_ABI_MINOR = 1)
 *   16 normalize_patchify
 *   24 layernorm
 *   32 gelu
 *   40 rope_2d
 *   48 varlen_sdpa
 *   56 spatial_merge
 *   64 row_gather
 *   72 scatter_embed
 * Every entry has signature
 *   KestrelStatus (*)(KestrelContext *, KestrelStream *, const <Args> *).
 */

#define KESTREL_VISION_EXT_NAME "kestrel.vision.ops"
#define KESTREL_VISION_EXT_VERSION 1u
#define KESTREL_VISION_EXT_ABI_MAJOR 1u
#define KESTREL_VISION_EXT_ABI_MINOR 1u
#define KESTREL_VISION_EXT_V1_SIZE 80u

/* normalize_patchify flags. */
#define KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST (1u << 0)
#define KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER (1u << 1)

/* gelu flags. 0 = exact erf GELU; bit0 selects tanh approximation. */
#define KESTREL_VISION_GELU_FLAG_TANH (1u << 0)

/* rope_2d flags. 0 = interleaved adjacent pairs; bit0 selects NeoX split-half. */
#define KESTREL_VISION_ROPE_FLAG_NEOX (1u << 0)

/* varlen_sdpa flags. bit0 selects causal attention (default non-causal). */
#define KESTREL_VISION_SDPA_FLAG_CAUSAL (1u << 0)

/* spatial_merge flags. 0 = patch-major grouped; bit0 = pixel-shuffle layout. */
#define KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE (1u << 0)

/* row_gather flags. bit0 makes negative indices zero-fill the destination row. */
#define KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE (1u << 0)

/* scatter_embed flags. bit0 allows duplicate positions (last source row wins). */
#define KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES (1u << 0)

/*
 * Normalize + patchify packed RGB8 bytes into compute-dtype patch vectors.
 * flags allowed bits: KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST (bit0),
 * KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER (bit1); other bits invalid.
 *
 * src:  UINT8 [num_patches, patch_dim], dense device bytes
 * dst:  compute dtype [num_patches, patch_dim]; must not overlap src
 * mean: [3] RGB float means; every value must be finite
 * std:  [3] RGB float standard deviations; every value must be finite and > 0
 * num_patches == src.shape[0]; num_patches may be 0 (succeeds after validation).
 * patch_size > 0, temporal_patch_size > 0,
 * patch_dim == temporal_patch_size * patch_size * patch_size * 3,
 * num_patches == src.shape[0], patch_dim == src.shape[1],
 * dst.shape == src.shape (same num_patches and patch_dim).
 *
 * Input pixel order is fixed: patch p holds T temporal slices, P=patch_size
 * rows and P columns of RGB pixels:
 *   src[p, ((t * P + dy) * P + dx) * 3 + c], c in {0=R,1=G,2=B}.
 * Normalized value for channel c:
 *   y = (float(src_byte) / 255.0 - mean[c]) / std[c]
 * evaluated in FP32 (CPU reference in FP64) and cast to dst compute dtype.
 *
 * Output element order per patch p (D = patch_dim, PP = P*P, pixel index
 * s = t*PP + dy*P + dx), selected by flags:
 *   bit0=0, bit1=0  [T,H,W,C] interleaved temporal-outer:
 *                   dst[p*D + ((t*P+dy)*P+dx)*3 + c]
 *   bit0=0, bit1=1  [H,W,T,C] interleaved temporal-inner:
 *                   dst[p*D + (((dy*P+dx)*T + t)*3 + c)]
 *   bit0=1, bit1=0  [C,T,H,W] channel-first temporal-outer:
 *                   dst[p*D + c*T*PP + ((t*P+dy)*P+dx)]
 *   bit0=1, bit1=1  [C,H,W,T] channel-first temporal-inner:
 *                   dst[p*D + c*T*PP + (dy*P+dx)*T + t]
 * num_patches == 0 succeeds without writing dst.
 */
typedef struct KestrelVisionNormalizePatchifyArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView src;
    KestrelTensorView dst;
    float mean[3];
    float std[3];
    uint32_t num_patches;
    uint32_t patch_size;
    uint32_t temporal_patch_size;
    uint32_t patch_dim;
} KestrelVisionNormalizePatchifyArgs;

/*
 * Layer normalization over rows of width cols. flags must be 0.
 *
 * input:  [rows, cols] compute dtype
 * weight: [cols] compute dtype (gamma), same dtype as input
 * bias:   optional [cols] compute dtype (beta), same dtype as input; absent
 *         when buffer == NULL
 * out:    [rows, cols] compute dtype, same dtype as input
 * rows, cols match input.shape; cols > 0; rows == 0 succeeds without writing.
 * eps finite and >= 0.
 *
 * input may alias out exactly (identical dense span; in-place update is
 * supported). Any other input/out overlap is invalid. weight and bias must not
 * overlap out. weight and bias are read-only.
 *
 * Semantics per row r (all reductions in FP32; CPU reference in FP64):
 *   mean = (1/cols) * sum_c x[r,c]
 *   var  = (1/cols) * sum_c (x[r,c] - mean)^2   (population variance)
 *   inv  = 1 / sqrt(var + eps)
 *   out[r,c] = cast((x[r,c] - mean) * inv * weight[c]
 *                   + (bias present ? bias[c] : 0))
 * Every row is fully read before any element of that row is written.
 */
typedef struct KestrelVisionLayernormArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView weight;
    KestrelTensorView bias;
    KestrelTensorView out;
    uint32_t rows;
    uint32_t cols;
    float eps;
    uint32_t reserved0;
} KestrelVisionLayernormArgs;

/*
 * Elementwise GELU. flags allowed bits: KESTREL_VISION_GELU_FLAG_TANH (bit0);
 * other bits invalid.
 *
 * input: [shape] compute dtype
 * out:   same rank/shape compute dtype; must not partially overlap input
 * count: element count; must equal numel(input) == numel(out)
 *
 * input and out may alias exactly (in-place GELU supported). count == 0
 * succeeds after validation.
 *
 * flags bit0=0: exact GELU  cast(0.5 * x * (1 + erf(x / sqrt(2))))
 * flags bit0=1: tanh GELU   cast(0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))))
 * evaluated in FP32 (CPU reference in FP64) on the widened input value.
 */
typedef struct KestrelVisionGeluArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView out;
    uint32_t count;
    uint32_t reserved0;
} KestrelVisionGeluArgs;

/*
 * 2D rotary position embedding applied in place to q and k. flags allowed
 * bits: KESTREL_VISION_ROPE_FLAG_NEOX (bit0); other bits invalid.
 *
 * q:     [tokens, num_q_heads * head_dim] compute dtype, modified in place
 * k:     [tokens, num_kv_heads * head_dim] compute dtype, same dtype as q,
 *        modified in place
 * cos:   [tokens, head_dim/2] F32
 * sin:   [tokens, head_dim/2] F32
 * tokens, num_q_heads, num_kv_heads, head_dim fields match views;
 * num_q_heads > 0, num_kv_heads > 0, head_dim >= 4 and head_dim % 4 == 0.
 * cos/sin must be dense and must not overlap q or k. q and k must not overlap
 * each other. tokens == 0 succeeds without writing.
 *
 * For token t, each head h (q heads use q row [t, h*head_dim], k heads use k
 * row [t, h*head_dim]) and pair i in 0..head_dim/2:
 *   c = cos[t, i], s = sin[t, i]
 *   flags bit0=0 interleaved: off0 = 2*i, off1 = 2*i+1
 *   flags bit0=1 NeoX:        off0 = i,   off1 = i + head_dim/2
 *   x0' = x0 * c - x1 * s
 *   x1' = x1 * c + x0 * s
 * Applied to both q and k in FP32 (CPU reference in FP64), then stored in
 * place with compute-dtype cast. The per-token (h, w) frequencies are supplied
 * by the caller's cos/sin tables (kestrel-vision build_rope_2d_tables ordering).
 */
typedef struct KestrelVisionRope2dArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k;
    KestrelTensorView cos;
    KestrelTensorView sin;
    uint32_t tokens;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
} KestrelVisionRope2dArgs;

/*
 * Variable-length (multi-image) scaled dot-product attention over packed
 * sequences. flags allowed bits: KESTREL_VISION_SDPA_FLAG_CAUSAL (bit0);
 * other bits invalid.
 *
 * q:          [total_tokens, num_q_heads * head_dim] compute dtype
 * k:          [total_tokens, num_kv_heads * head_dim] compute dtype
 * v:          [total_tokens, num_kv_heads * head_dim] compute dtype
 * out:        [total_tokens, num_q_heads * head_dim] compute dtype; must not
 *             overlap q, k, v or cu_seqlens
 * cu_seqlens: [num_seqs + 1] INT32 cumulative token offsets
 * softmax_scale: finite F32 applied directly to dot products
 *
 * All q/k/v/out share the same compute dtype (F32/F16/BF16). num_q_heads > 0,
 * num_kv_heads > 0, num_q_heads % num_kv_heads == 0, head_dim > 0.
 * total_tokens = q.shape[0] must equal k/v/out.shape[0].
 * cu_seqlens[0] == 0, non-decreasing, cu_seqlens[num_seqs] == total_tokens;
 * empty sequences (cu[s] == cu[s+1]) are allowed. Malformed cu_seqlens returns
 * KESTREL_ERR_INVALID_ARG. num_seqs == 0 requires cu_seqlens shape [1] with
 * cu_seqlens[0] == 0 and total_tokens == 0.
 *
 * Semantics: GQA with group = num_q_heads / num_kv_heads; query head h uses kv
 * head h / group. For each sequence s and query row t in [cu[s], cu[s+1]):
 *   non-causal: attend key rows [cu[s], cu[s+1])
 *   causal:     attend key rows [cu[s], t + 1] (inclusive)
 *   score_j = dot(q[t,h], k[j,kvh]) * softmax_scale
 *   weight_j = exp(score_j - max) / sum exp(...)  (FP32 softmax)
 *   out[t,h] = cast(sum_j weight_j * v[j,kvh])
 * Every query row is independent and deterministic; all visible keys receive
 * the online FP32 softmax accumulation (CPU reference accumulates in FP64).
 * Backends may return KESTREL_ERR_UNSUPPORTED for oversized head_dim (v1 NVIDIA
 * supports head_dim <= 1024). total_tokens == 0 succeeds after validation.
 */
typedef struct KestrelVisionVarlenSdpaArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k;
    KestrelTensorView v;
    KestrelTensorView out;
    KestrelTensorView cu_seqlens;
    float softmax_scale;
    uint32_t num_seqs;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t reserved0;
} KestrelVisionVarlenSdpaArgs;

/*
 * Spatial patch merger across packed images. flags allowed bits:
 * KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE (bit0); other bits invalid.
 *
 * input:      [num_patches, hidden_size] compute dtype
 * output:     [total_merged, hidden_size * merge_size * merge_size] compute
 *             dtype, same dtype as input; must not overlap input/grid/cu
 * grid_hw:    [num_images, 2] INT32, each row {grid_h, grid_w}
 * cu_seqlens: [num_images + 1] INT32 cumulative patch offsets per image
 * num_images, num_patches, hidden_size, merge_size fields match views.
 *
 * hidden_size > 0, merge_size > 0, num_patches % (merge_size^2) == 0,
 * total_merged = num_patches / merge_size^2,
 * output.shape == [total_merged, hidden_size * merge_size^2],
 * input.shape == [num_patches, hidden_size].
 * cu_seqlens[0] == 0, non-decreasing, cu_seqlens[num_images] == num_patches;
 * each grid_h, grid_w > 0, divisible by merge_size, and
 * grid_h * grid_w == cu_seqlens[i+1] - cu_seqlens[i]. Malformed -> INVALID_ARG.
 * num_images == 0 requires grid_hw shape [0, 2], cu_seqlens shape [1] = {0},
 * num_patches == 0.
 *
 * Merged token order: images in order; within image i, blocks (bh, bw) in
 * row-major order with bh in 0..grid_h/m-1, bw in 0..grid_w/m-1. Sub-patch
 * order within a block: mh in 0..m-1, mw in 0..m-1 (row-major), sub = mh*m+mw.
 * Source patch for image i at patch offset img_start = cu_seqlens[i]:
 *   src = img_start + (bh*m + mh) * grid_w + (bw*m + mw)
 * Output row r = merged-token index (running sum of (grid_h/m)*(grid_w/m)).
 * Let m2 = merge_size^2. For each channel c in 0..hidden_size-1 and sub in
 * 0..m2-1, reading x = input[src, c]:
 *   flags bit0=0 (patch-major grouped, Pixtral-style concatenation):
 *     output[r, sub * hidden_size + c] = x
 *   flags bit0=1 (pixel-shuffle / channel-major interleaved, matching Glimmer
 *     hidden.view(-1, m2, hidden).permute(0,2,1).reshape(-1, hidden*m2)):
 *     output[r, c * m2 + sub] = x
 * This is a reproducible copy/permutation; no arithmetic is performed.
 */
typedef struct KestrelVisionSpatialMergeArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView output;
    KestrelTensorView grid_hw;
    KestrelTensorView cu_seqlens;
    uint32_t num_images;
    uint32_t num_patches;
    uint32_t hidden_size;
    uint32_t merge_size;
} KestrelVisionSpatialMergeArgs;

/*
 * Gather rows from src into dst by INT32 indices. flags allowed bits:
 * KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE (bit0); other bits invalid.
 *
 * src:     [rows, cols] compute dtype
 * indices: [out_rows] INT32
 * dst:     [out_rows, cols] compute dtype, same dtype as src; must not overlap
 *          src or indices
 * cols > 0, rows >= 0, out_rows >= 0; out_rows == 0 succeeds after validation.
 *
 * Every index must be < rows, otherwise KESTREL_ERR_INVALID_ARG. Negative index
 * handling: flags bit0=0 rejects any negative index with KESTREL_ERR_INVALID_ARG;
 * flags bit0=1 writes an all-zero row to dst for any negative index.
 * Semantics for i in 0..out_rows-1:
 *   idx = indices[i]
 *   if idx >= 0: dst[i, :] = src[idx, :] (compute-dtype copy)
 *   else if bit0 set: dst[i, :] = 0
 * Used for Glimmer window_index gather and inverse/reverse permutation gathers.
 */
typedef struct KestrelVisionRowGatherArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView src;
    KestrelTensorView indices;
    KestrelTensorView dst;
} KestrelVisionRowGatherArgs;

/*
 * Scatter vision embedding rows into a destination token tensor. flags allowed
 * bits: KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES (bit0); other bits invalid.
 *
 * src:       [count, hidden_size] compute dtype
 * positions: [count] INT32 token offsets in dst
 * dst:       [tokens, hidden_size] compute dtype, same dtype as src; must not
 *            overlap src or positions
 * count, tokens, hidden_size match view shapes; hidden_size > 0.
 * count == 0 or tokens == 0 succeeds after validation (count > 0 with
 * tokens == 0 still validates positions: valid non-negative positions are
 * out of range and negative positions are skipped).
 *
 * Position semantics (validated on host):
 *   - position < 0: skipped (no write; -1 is the canonical filtered/placeholder
 *     position, matching upstream scatter_embed_fp16 negative-ignored behavior)
 *   - position >= tokens: KESTREL_ERR_INVALID_ARG
 *   - duplicate positions among non-negative entries: rejected with
 *     KESTREL_ERR_INVALID_ARG unless bit0 is set. With bit0 set duplicates are
 *     allowed and deterministic last-write-wins: source rows are applied in
 *     ascending row order (0..count-1), so the largest source row index mapping
 *     to a destination token supplies that dst row.
 * Semantics: dst[positions[i], :] = src[i, :] for every position[i] >= 0;
 * destination rows not referenced by any non-negative position are unchanged.
 * A skipped entry performs no write at all (including no zero-fill).
 */
typedef struct KestrelVisionScatterEmbedArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView src;
    KestrelTensorView positions;
    KestrelTensorView dst;
    uint32_t count;
    uint32_t tokens;
    uint32_t hidden_size;
    uint32_t reserved0;
} KestrelVisionScatterEmbedArgs;

/*
 * Generic vision extension v1 ("kestrel.vision.ops", version 1, ABI 1.1).
 * struct_size must be KESTREL_VISION_EXT_V1_SIZE (80 bytes), version must be
 * KESTREL_VISION_EXT_VERSION (1), abi_major must be KESTREL_VISION_EXT_ABI_MAJOR
 * (1), abi_minor must be KESTREL_VISION_EXT_ABI_MINOR (1). All eight function
 * pointers must be non-null.
 */
typedef struct KestrelVisionApi {
    uint32_t struct_size;
    uint32_t version;
    uint32_t abi_major;
    uint32_t abi_minor;
    KestrelStatus (*normalize_patchify)(KestrelContext *, KestrelStream *, const KestrelVisionNormalizePatchifyArgs *);
    KestrelStatus (*layernorm)(KestrelContext *, KestrelStream *, const KestrelVisionLayernormArgs *);
    KestrelStatus (*gelu)(KestrelContext *, KestrelStream *, const KestrelVisionGeluArgs *);
    KestrelStatus (*rope_2d)(KestrelContext *, KestrelStream *, const KestrelVisionRope2dArgs *);
    KestrelStatus (*varlen_sdpa)(KestrelContext *, KestrelStream *, const KestrelVisionVarlenSdpaArgs *);
    KestrelStatus (*spatial_merge)(KestrelContext *, KestrelStream *, const KestrelVisionSpatialMergeArgs *);
    KestrelStatus (*row_gather)(KestrelContext *, KestrelStream *, const KestrelVisionRowGatherArgs *);
    KestrelStatus (*scatter_embed)(KestrelContext *, KestrelStream *, const KestrelVisionScatterEmbedArgs *);
} KestrelVisionApi;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_VISION_EXT_V1_H */