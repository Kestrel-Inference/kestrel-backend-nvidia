#ifndef KESTREL_QWEN4_MOE_RING_EXT_V1_H
#define KESTREL_QWEN4_MOE_RING_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Optional Qwen4 device-side MoE routing ring extension ("qwen4.moe.ring",
 * version 1).
 *
 * The ring is a caller-allocated, device-accessible mapped host table of
 * FLIGHT lanes. Every lane owns a 128-byte cache line:
 *
 *   +0  u64            SLOT_REQUEST  last step the device asked for
 *   +8  u64            SLOT_ANSWER   last step the host answered (step|1<<63
 *                                    marks a failed step)
 *   +16 u32            SLOT_PULSE    host heartbeat counter
 *   +20 u32            SLOT_VIOLATED protocol violation (diagnostic)
 *   +24 u64            SLOT_EXPIRED  step the device gave up on
 *   +32 u64            SLOT_LAUNCH   current launch step (host-written
 *                                     before each launch; kernels read it)
 *
 * Payload for lane (step % lanes) sits in the caller's ids/prob regions at the
 * lane offset. Words are written with release semantics and loaded with
 * acquire semantics; answers only increase, so a late answer for an older
 * step never overwrites a newer one.
 *
 *   moe_route_publish: runs the router selection on `stream`, copies ids/prob
 *     to the mapped lane, reads `step` from SLOT_LAUNCH, resets SLOT_VIOLATED,
 *     fences at system scope and releases `step` into SLOT_REQUEST.
 *
 *   ring_wait: enqueues a single-thread kernel on `stream` that reads
 *     SLOT_LAUNCH for `step` and returns when SLOT_REQUEST != step (not
 *     asked), or SLOT_ANSWER == step, or SLOT_ANSWER == step | FAILED.
 *     Otherwise it spins; every 64 spins it
 *     samples SLOT_PULSE and when the pulse is unchanged for PULSE_SPINS
 *     samples it stores `step` into SLOT_EXPIRED and returns. It never writes
 *     the answer: the host decides whether to re-run the single step.
 *
 *   ring_raise: enqueues a single-thread kernel on `stream` that fences at
 *     system scope and releases `step | failed_bit` into SLOT_ANSWER.
 *
 *   ring_support: reports capability bits for the context's device: bit 0 set
 *     when the device can dereference mapped host memory (unified
 *     addressing). Callers must not use the ring when bit 0 is clear.
 *
 *   ring_poke: enters the CUDA driver on `stream` once and returns
 *     KESTREL_OK. Device writes into mapped host memory become host-visible
 *     only when the driver is entered; a host polling a lane must call this
 *     each spin so it observes the request word. It never synchronizes.
 *
 * These operations are additive and do not change any Kestrel ABI v1.0 struct
 * layout. Plugins that do not implement this extension return
 * KESTREL_ERR_UNSUPPORTED from query_extension and callers keep the
 * base-ABI path.
 */
#define KESTREL_QWEN4_MOE_RING_EXT_NAME "qwen4.moe.ring"
#define KESTREL_QWEN4_MOE_RING_EXT_VERSION 1u
#define KESTREL_QWEN4_MOE_RING_EXT_V1_SIZE 48u

/* ring_support capability bits */
#define KESTREL_QWEN4_RING_SUPPORT_MAPPED 1u

/* Lane geometry and protocol words. */
#define KESTREL_MOE_RING_LANE_BYTES 128u
#define KESTREL_MOE_RING_ANSWER_FAILED (1ull << 63)
#define KESTREL_MOE_RING_PULSE_SPINS 1500000ull

/* moe_route_publish flags: bit 0 renormalizes the top-k probabilities like
 * moe_route. Other bits are rejected with KESTREL_ERR_INVALID_ARG. */
#define KESTREL_MOE_RING_FLAG_NORM_TOPK_PROB (1u << 0)

typedef struct KestrelMoeRoutePublishArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hidden;          /* [T, hidden_size] compute dtype */
    KestrelPreparedWeight *router_weight;
    KestrelTensorView selected_idx;    /* [T, top_k] UINT32 (device) */
    KestrelTensorView selected_prob;   /* [T, top_k] F32 (device) */
    uint64_t ring_ids;                 /* mapped: int32 entries for this lane */
    uint64_t ring_prob;                /* mapped: f32 entries for this lane */
    uint64_t ring_launch;              /* mapped lane SLOT_LAUNCH word */
    uint64_t ring_request;             /* mapped lane SLOT_REQUEST word */
    uint64_t ring_violated;            /* mapped lane SLOT_VIOLATED word */
    uint32_t entries;                  /* tokens * top_k */
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t reserved0;
    uint32_t reserved1;
} KestrelMoeRoutePublishArgs;

typedef struct KestrelMoeRingWaitArgs {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t launch;                   /* mapped SLOT_LAUNCH */
    uint64_t request;                  /* mapped SLOT_REQUEST */
    uint64_t answer;                   /* mapped SLOT_ANSWER */
    uint64_t pulse;                    /* mapped SLOT_PULSE */
    uint64_t expired;                  /* mapped SLOT_EXPIRED out */
    uint64_t violated;                 /* mapped SLOT_VIOLATED out */
    uint32_t reserved0;
    uint32_t reserved1;
} KestrelMoeRingWaitArgs;

typedef struct KestrelMoeRingRaiseArgs {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t answer;                   /* mapped SLOT_ANSWER */
    uint64_t launch;                   /* mapped SLOT_LAUNCH (reads step) */
    uint32_t failed;                   /* non-zero: step | ANSWER_FAILED */
    uint32_t reserved0;
} KestrelMoeRingRaiseArgs;

typedef struct KestrelQwen4MoeRingExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*moe_route_publish)(
        KestrelContext *,
        KestrelStream *,
        const KestrelMoeRoutePublishArgs *);
    KestrelStatus (*ring_wait)(
        KestrelContext *,
        KestrelStream *,
        const KestrelMoeRingWaitArgs *);
    KestrelStatus (*ring_raise)(
        KestrelContext *,
        KestrelStream *,
        const KestrelMoeRingRaiseArgs *);
    KestrelStatus (*ring_support)(
        KestrelContext *,
        uint32_t *out_flags);
    KestrelStatus (*ring_poke)(
        KestrelContext *,
        KestrelStream *);
} KestrelQwen4MoeRingExtensionV1;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_QWEN4_MOE_RING_EXT_V1_H */
