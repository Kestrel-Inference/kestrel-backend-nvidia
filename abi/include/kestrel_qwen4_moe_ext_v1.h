#ifndef KESTREL_QWEN4_MOE_EXT_V1_H
#define KESTREL_QWEN4_MOE_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Optional Qwen4 MoE decode fast-path extension ("qwen4.moe.ops", version 1).
 *
 * Query this vtable from the core KestrelBackendApi.query_extension entry
 * point with the exact name and version constants below. Returned
 * KestrelExtensionInfo.vtable points at a matching table valid for the plugin
 * lifetime; callers must validate the returned version and table struct_size
 * before accessing entries. When the plugin does not implement this extension,
 * query_extension returns KESTREL_ERR_UNSUPPORTED and callers must fall back
 * to the base ABI.
 *
 * moe_forward_cached_resume:
 *   Completes a cached MoE forward whose routing selected experts that were
 *   missing from the expert pool at the time of the first call. Callers run
 *   moe_forward_cached eagerly (without a host D2H sync before launching it);
 *   that call writes the resident/shared partials and a per-assignment
 *   missing mask into the stream workspace. The caller then asynchronously
 *   checks the route, uploads any missing experts, publishes the updated
 *   expert_slots table on the same stream, and calls this op on the same
 *   stream with the same argument geometry and buffers. The op recomputes only
 *   the routed assignments whose expert slot was invalid during the first
 *   call (now valid in expert_slots) into the retained mid/partial workspace
 *   and re-runs the combine, overwriting `out` with the same result the full
 *   forward would have produced. Assignments whose experts are still invalid
 *   remain zero-contribution so the caller can apply its fallback.
 *
 *   Preconditions (violations return KESTREL_ERR_UNSUPPORTED or
 *   KESTREL_ERR_INVALID_ARG; on UNSUPPORTED callers must fall back to a full
 *   moe_forward_cached call):
 *     - The immediately preceding workspace-using op on `stream` for this
 *       geometry was moe_forward_cached with the same tokens/geometry and no
 *       intervening workspace allocation/growth on that stream.
 *     - Callers must not overwrite pool slots used by assignments that were
 *       resident during the first call (pin selected experts) between the two
 *       calls.
 *     - Supported on the small-batch BF16 MMA/block-scaled path used by Qwen4
 *       decode (tokens <= 16, top_k <= 8, BF16, quantized pool). Other shapes
 *       return KESTREL_ERR_UNSUPPORTED.
 *     - The argument contract and validation rules of
 *       KestrelMoeForwardCachedArgs apply unchanged.
 *
 * This extension is additive and does not change any Kestrel ABI v1.0 struct
 * layout. `moe_forward_cached` remains valid for all callers.
 */
#define KESTREL_QWEN4_MOE_EXT_NAME "qwen4.moe.ops"
#define KESTREL_QWEN4_MOE_EXT_VERSION 1u
#define KESTREL_QWEN4_MOE_EXT_V1_SIZE 16u
typedef struct KestrelQwen4MoeExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*moe_forward_cached_resume)(
        KestrelContext *,
        KestrelStream *,
        const KestrelMoeForwardCachedArgs *);
} KestrelQwen4MoeExtensionV1;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_QWEN4_MOE_EXT_V1_H */
