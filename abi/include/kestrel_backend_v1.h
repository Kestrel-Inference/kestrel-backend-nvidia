#ifndef KESTREL_BACKEND_V1_H
#define KESTREL_BACKEND_V1_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Kestrel Runtime backend plugin C ABI, major version 1.
 *
 * Backend ABI v1 defines a generic core vtable and model-owned extension
 * vtables. KestrelBackendApi carries device, memory, stream, event, weight,
 * generic tensor-op, MoE/expert-pool, graph, and extension query entries.
 * Model-specific op sets are exposed through query_extension by name and exact
 * version using the extension contract headers included with model packages.
 *
 * Versioning and struct_size protocol:
 * - Every struct starts with uint32_t struct_size. The caller always sets it to
 *   the number of bytes it provides.
 * - Out-structs (KestrelPluginInfo, KestrelDeviceCaps, KestrelBackendApi,
 *   KestrelExtensionInfo): the caller initializes struct_size to its compiled
 *   struct size before the call. The callee writes at most min(caller_size,
 *   callee_size) bytes, sets out->struct_size to its own full struct size, and
 *   never writes past caller_size bytes. The host requires out->struct_size to
 *   be at least the full v1.0 size for the struct.
 * - In-structs (views and args): the caller sets struct_size to at least the
 *   full v1.0 struct size. The callee rejects sizes smaller than its v1.0
 *   struct size with KESTREL_ERR_INVALID_ARG and reads only fields present in
 *   min(caller_size, callee_size), so larger caller sizes are tolerated without
 *   writing trailing bytes.
 * - ABI v1.0 (major 1, minor 0) is required exactly: query and open reject any
 *   other major/minor, including any nonzero minor, with KESTREL_ERR_UNSUPPORTED.
 *   A vtable returned by kestrel_plugin_open_v1 must be the full v1.0 table with
 *   api->struct_size >= KESTREL_BACKEND_API_SIZE (400 bytes, 48 function
 *   pointers), api->abi_major == 1, and api->abi_minor == 0. The 16-byte header
 *   is followed by the 34 base entries through `sample` (with required
 *   `query_extension`), eight optional generic entries (`sigmoid_mul` through
 *   `moe_forward_cached`), four optional graph entries (`stream_begin_capture`
 *   through `graph_destroy`), and one optional tail entry
 *   (`expert_pool_upload_batch`). KESTREL_BACKEND_API_SIZE (400) is the full
 *   v1.0 table size. All 34 base entries and `query_extension` must be non-null;
 *   optional generic, graph, and batch entries may be NULL and callers that
 *   need them must check or return KESTREL_ERR_UNSUPPORTED.
 * - Extensions returned by `query_extension` are tables starting with
 *   uint32_t struct_size and uint32_t version. The caller must validate the
 *   returned version and struct_size before accessing entries. Extension
 *   vtables are valid for the lifetime of the plugin and are described by
 *   separate model-owned extension headers.
 *
 * Common conventions:
 * - Optional tensor views: buffer == NULL means the view is absent/not used.
 *   Mandatory views with buffer == NULL return KESTREL_ERR_INVALID_ARG. A
 *   KestrelDataSource is absent when kind == KESTREL_SOURCE_NONE; HOST uses
 *   host_data/host_bytes, DEVICE uses buffer/byte_offset/byte_length.
 * - Fixed char arrays hold NUL-terminated UTF-8 strings (truncated to fit).
 * - All handles are plugin-owned opaque objects. Release all
 *   KestrelPreparedWeight, KestrelGraph, KestrelEvent, KestrelStream,
 *   KestrelExpertPool, and KestrelBuffer/KestrelHostBuffer handles before
 *   destroying their owning KestrelContext; destroy all contexts before
 *   plugin_release. An expert pool belongs to the context that created it,
 *   must not be used after expert_pool_destroy, and must be destroyed only
 *   after previously enqueued operations that reference it have completed.
 * - Host quantized matrix descriptors (KestrelHostQuantMatrix and the
 *   KestrelExpertUpload entries passed to expert_pool_upload_batch) are plain
 *   POD in-structs. Their data/scales host pointers are valid only for the
 *   duration of the expert_pool_upload or expert_pool_upload_batch call; the
 *   plugin must not retain them after returning.
 * - No C++ exception, longjmp, or panic may cross the ABI boundary.
 * - Null required pointer arguments return KESTREL_ERR_INVALID_ARG.
 */

#if defined(_WIN32)
#  if defined(KESTREL_BACKEND_PLUGIN_BUILD)
#    define KESTREL_BACKEND_API __declspec(dllexport)
#  else
#    define KESTREL_BACKEND_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define KESTREL_BACKEND_API __attribute__((visibility("default")))
#else
#  define KESTREL_BACKEND_API
#endif

#define KESTREL_BACKEND_ABI_MAJOR 1u
#define KESTREL_BACKEND_ABI_MINOR 0u
#define KESTREL_BACKEND_API_SIZE 400u
#define KESTREL_EXTENSION_INFO_SIZE 24u
#define KESTREL_DEVICE_CAPS_VERSION 1u
#define KESTREL_MAX_TENSOR_RANK 4u

typedef uint32_t KestrelStatus;
#define KESTREL_OK 0u
#define KESTREL_ERR_INVALID_ARG 1u
#define KESTREL_ERR_UNSUPPORTED 2u
#define KESTREL_ERR_OUT_OF_MEMORY 3u
#define KESTREL_ERR_DEVICE 4u
#define KESTREL_ERR_CANCELLED 5u
#define KESTREL_ERR_ABORTED 6u
#define KESTREL_ERR_INTERNAL 7u
#define KESTREL_ERR_NOT_FOUND 8u
#define KESTREL_ERR_BUFFER_TOO_SMALL 9u

typedef uint32_t KestrelDType;
#define KESTREL_DTYPE_UNKNOWN 0u
#define KESTREL_DTYPE_F32 1u
#define KESTREL_DTYPE_F16 2u
#define KESTREL_DTYPE_BF16 3u
#define KESTREL_DTYPE_FP8_E4M3 4u
#define KESTREL_DTYPE_FP8_E5M2 5u
#define KESTREL_DTYPE_INT8 6u
#define KESTREL_DTYPE_UINT8 7u
#define KESTREL_DTYPE_INT32 8u
#define KESTREL_DTYPE_UINT32 9u
#define KESTREL_DTYPE_INT64 10u
#define KESTREL_DTYPE_UINT64 11u
#define KESTREL_DTYPE_INT4 12u
#define KESTREL_DTYPE_UINT4 13u
#define KESTREL_DTYPE_NVFP4 14u
#define KESTREL_DTYPE_MXFP4 15u
#define KESTREL_DTYPE_MXFP8 16u
#define KESTREL_DTYPE_BIT(d) (1ULL << (d))

#define KESTREL_QUANT_NONE 0u
#define KESTREL_QUANT_PER_TENSOR 1u
#define KESTREL_QUANT_PER_CHANNEL 2u
#define KESTREL_QUANT_PER_GROUP 3u
#define KESTREL_QUANT_BLOCK_SCALED 4u
/* Native GGML block formats stored as raw row-major block payloads. */
#define KESTREL_QUANT_GGUF_Q4_0 5u
#define KESTREL_QUANT_GGUF_Q4_1 6u
#define KESTREL_QUANT_GGUF_Q5_0 7u
#define KESTREL_QUANT_GGUF_Q5_1 8u
#define KESTREL_QUANT_GGUF_Q8_0 9u
#define KESTREL_QUANT_GGUF_Q8_1 10u
#define KESTREL_QUANT_GGUF_Q2_K 11u
#define KESTREL_QUANT_GGUF_Q3_K 12u
#define KESTREL_QUANT_GGUF_Q4_K 13u
#define KESTREL_QUANT_GGUF_Q5_K 14u
#define KESTREL_QUANT_GGUF_Q6_K 15u
#define KESTREL_QUANT_GGUF_Q8_K 16u
#define KESTREL_QUANT_GGUF_IQ4_NL 17u
#define KESTREL_QUANT_GGUF_IQ4_XS 18u
/* OCP MX block formats stored as raw row-major block payloads. */
#define KESTREL_QUANT_MXFP4 19u
#define KESTREL_QUANT_MXFP8_E4M3 20u
#define KESTREL_QUANT_MXFP8_E5M2 21u
/* IQ grid GGML block formats (appended after OCP MX kinds). */
#define KESTREL_QUANT_GGUF_IQ3_XXS 22u
#define KESTREL_QUANT_GGUF_IQ3_S 23u
#define KESTREL_QUANT_GGUF_IQ2_XXS 24u
#define KESTREL_QUANT_GGUF_IQ2_XS 25u
#define KESTREL_QUANT_GGUF_IQ2_S 26u
#define KESTREL_QUANT_GGUF_IQ1_S 27u
#define KESTREL_QUANT_GGUF_IQ1_M 28u
/* NVFP4 E2M1 group-16 with E4M3 scales and trailing F32 global scale. */
#define KESTREL_QUANT_NVFP4 29u
#define KESTREL_QUANT_BIT(k) (1ULL << (k))
#define KESTREL_QUANT_FLAG_ASYMMETRIC (1u << 0)
#define KESTREL_QUANT_FLAG_ZERO_POINT (1u << 1)
#define KESTREL_QUANT_FLAG_2D_BLOCK (1u << 2)

/*
 * v1.0 canonical quantized weight layouts (symmetric, no zero point).
 *
 * A KestrelWeightView with quant.kind != KESTREL_QUANT_NONE selects one of the
 * layouts below. A plugin that advertises the matching KESTREL_QUANT_BIT(kind)
 * in KestrelDeviceCaps.quant_mask must accept prepare_weight for that layout,
 * and every op consuming the resulting KestrelPreparedWeight must behave as if
 * the logical weight[rows, cols] had been dequantized to FP32 with the formula
 * below before the op's normal FP32 arithmetic. Quantization metadata does not
 * change an op's logical shape or compute dtype.
 *
 * 1. KESTREL_QUANT_BLOCK_SCALED (INT4, group_size = 32):
 *    quant.struct_size = sizeof(KestrelQuantSchema),
 *    kind = KESTREL_QUANT_BLOCK_SCALED,
 *    storage_dtype = KESTREL_DTYPE_INT4,
 *    scale_dtype = KESTREL_DTYPE_F16,
 *    zero_point_dtype = KESTREL_DTYPE_UNKNOWN, group_size = 32, flags = 0,
 *    reserved0 = 0.
 *    Logical shape [rows, cols] must have positive rows and cols divisible by
 *    32. view.dtype = KESTREL_DTYPE_INT4, view.flags = 0, strides = [cols, 1].
 *    data bytes = rows * cols / 2 in row-major group order: each group of 32
 *    consecutive elements along cols occupies 16 bytes, even element in the
 *    low nibble and odd element in the high nibble of each byte, each nibble
 *    a signed two's-complement 4-bit integer q in [-8, 7]. scales bytes =
 *    rows * (cols / 32) * 2, little-endian IEEE 754 binary16 in row-major
 *    group order. zero_points must be absent (kind KESTREL_SOURCE_NONE).
 *    Dequantized weight[r, c] = q * scale[r * (cols / 32) + c / 32] in FP32;
 *    a zero scale dequantizes the group to zero.
 *
 * 2. KESTREL_QUANT_PER_CHANNEL (INT8, one scale per logical row):
 *    quant.struct_size = sizeof(KestrelQuantSchema),
 *    kind = KESTREL_QUANT_PER_CHANNEL,
 *    storage_dtype = KESTREL_DTYPE_INT8,
 *    scale_dtype = KESTREL_DTYPE_F16,
 *    zero_point_dtype = KESTREL_DTYPE_UNKNOWN, group_size = 0, flags = 0,
 *    reserved0 = 0.
 *    Logical shape [rows, cols] must have positive rows and cols.
 *    view.dtype = KESTREL_DTYPE_INT8, view.flags = 0, strides = [cols, 1].
 *    data bytes = rows * cols, row-major signed INT8 values q in [-128, 127];
 *    scales bytes = rows * 2, little-endian binary16 per row in row order;
 *    zero_points must be absent.
 *    Dequantized weight[r, c] = q * scale[r] in FP32.
 *
 * data and scales sources may each be HOST or DEVICE KestrelDataSource; both
 * must be valid. Any other quant kind, dtype, group size, flag combination,
 * shape or byte length is invalid or unsupported as appropriate.
 *
 * Native block layouts (GGUF and OCP MX) use raw block payloads with no
 * separate scales or zero-points sources. For every KESTREL_QUANT_GGUF_*,
 * KESTREL_QUANT_MXFP4, KESTREL_QUANT_MXFP8_E4M3 and KESTREL_QUANT_MXFP8_E5M2
 * weight view:
 *   - quant.struct_size = sizeof(KestrelQuantSchema),
 *     kind = the native KESTREL_QUANT_* constant,
 *     storage_dtype = KESTREL_DTYPE_UINT8,
 *     scale_dtype = KESTREL_DTYPE_UNKNOWN,
 *     zero_point_dtype = KESTREL_DTYPE_UNKNOWN,
 *     group_size = block_elements of the format (32 or 256),
 *     flags = 0, reserved0 = 0.
 *   - Logical shape [rows, cols] must have positive rows and cols, with cols
 *     divisible by block_elements. view.dtype = KESTREL_DTYPE_UINT8,
 *     view.flags = 0, view.strides = [cols, 1] (logical strides; the logical
 *     shape is retained for GEMM and embedding lookup). data holds exactly
 *     rows * (cols / block_elements) * block_bytes raw blocks in row-major
 *     order (rows outer, blocks along cols inner). scales and zero_points must
 *     be absent (kind KESTREL_SOURCE_NONE). Any other dtype, group size, flag,
 *     source, shape or byte length is invalid or unsupported as appropriate.
 *   - Every op consuming the resulting KestrelPreparedWeight behaves as if the
 *     logical weight[rows, cols] had been decoded block by block to FP32 using
 *     the GGML or OCP MX reference formula before the op's normal FP32
 *     arithmetic (in particular, logical shape and compute dtype are unchanged).
 *
 * 3. Native GGUF block formats (KESTREL_QUANT_GGUF_*):
 *    GGML block layouts, all with block_bytes below:
 *      KESTREL_QUANT_GGUF_Q4_0:    32 elements,  18 bytes
 *      KESTREL_QUANT_GGUF_Q4_1:    32 elements,  20 bytes
 *      KESTREL_QUANT_GGUF_Q5_0:    32 elements,  22 bytes
 *      KESTREL_QUANT_GGUF_Q5_1:    32 elements,  24 bytes
 *      KESTREL_QUANT_GGUF_Q8_0:    32 elements,  34 bytes
 *      KESTREL_QUANT_GGUF_Q8_1:    32 elements,  36 bytes
 *      KESTREL_QUANT_GGUF_Q2_K:   256 elements,  84 bytes
 *      KESTREL_QUANT_GGUF_Q3_K:   256 elements, 110 bytes
 *      KESTREL_QUANT_GGUF_Q4_K:   256 elements, 144 bytes
 *      KESTREL_QUANT_GGUF_Q5_K:   256 elements, 176 bytes
 *      KESTREL_QUANT_GGUF_Q6_K:   256 elements, 210 bytes
 *      KESTREL_QUANT_GGUF_Q8_K:   256 elements, 292 bytes
 *      KESTREL_QUANT_GGUF_IQ4_NL:  32 elements,  18 bytes
 *      KESTREL_QUANT_GGUF_IQ4_XS: 256 elements, 136 bytes
 *      KESTREL_QUANT_GGUF_IQ3_XXS: 256 elements, 98 bytes
 *      KESTREL_QUANT_GGUF_IQ3_S:  256 elements, 110 bytes
 *      KESTREL_QUANT_GGUF_IQ2_XXS: 256 elements, 66 bytes
 *      KESTREL_QUANT_GGUF_IQ2_XS: 256 elements, 74 bytes
 *      KESTREL_QUANT_GGUF_IQ2_S:  256 elements, 82 bytes
 *      KESTREL_QUANT_GGUF_IQ1_S:  256 elements, 66 bytes
 *      KESTREL_QUANT_GGUF_IQ1_M:  256 elements, 56 bytes
 *    Each block carries its own F16/F32 scale/dmin and packed quant codes in
 *    the canonical GGML byte order (for example Q4_K = F16 d, F16 dmin, 12-byte
 *    packed 6-bit scales/mins, then 128 bytes of low/high nibbles; Q6_K =
 *    128 bytes ql, 64 bytes qh, 16 signed 8-bit scales, F16 d; Q8_K = F32 d,
 *    256 signed INT8 codes, then 16 INT16 block sums). See the Rust
 *    GgufQuantType decoder for the exact per-format formulas.
 *
 * 4. Native OCP MX block formats:
 *      KESTREL_QUANT_MXFP4:       32 elements, 17 bytes
 *      KESTREL_QUANT_MXFP8_E4M3:  32 elements, 33 bytes
 *      KESTREL_QUANT_MXFP8_E5M2:  32 elements, 33 bytes
 *    Every 32-element block starts with one E8M0 scale byte followed by 16
 *    packed signed E2M1 nibbles (low nibble for the even element, high nibble
 *    for the odd element) for MXFP4, or 32 E4M3 / E5M2 element bytes for
 *    MXFP8. All blocks are stored row-major in the same packed form; decode
 *    maps E8M0 0xFF to NaN and preserves signed zero.
 *
 * 5. KESTREL_QUANT_NVFP4 (E2M1 group-16 with FP8 E4M3 scales and global scale):
 *    quant.struct_size = sizeof(KestrelQuantSchema),
 *    kind = KESTREL_QUANT_NVFP4,
 *    storage_dtype = KESTREL_DTYPE_UINT8,
 *    scale_dtype = KESTREL_DTYPE_UINT8,
 *    zero_point_dtype = KESTREL_DTYPE_UNKNOWN, group_size = 16, flags = 0,
 *    reserved0 = 0.
 *    Logical shape [rows, cols] must have positive rows and cols divisible by
 *    16. view.dtype = KESTREL_DTYPE_UINT8, view.flags = 0, strides = [cols, 1].
 *    data bytes = rows * cols / 2 raw row-major signed E2M1 nibbles (low nibble
 *    for the even column, high nibble for the odd column; LUT
 *    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]).
 *    scales bytes = rows * (cols / 16) OCP FP8 E4M3FN scale bytes in row-major
 *    group order, followed by a trailing 4-byte little-endian F32 effective
 *    global scale (finite and positive). The trailing global scale makes the
 *    payload self-contained for WeightView and KestrelHostQuantMatrix pool
 *    uploads; plugins may strip it internally when storing E4M3 bytes only.
 *    zero_points must be absent (kind KESTREL_SOURCE_NONE).
 *    Dequantized weight[r, c] = LUT[nibble(r, c)] *
 *    decode_e4m3fn(scale[r * (cols / 16) + c / 16]) * effective_global_scale
 *    in FP32. For expert pools, gate_up and down matrices each carry their own
 *    trailing global scale; pool uploads strip it into per-slot global scale
 *    state.
 */

#define KESTREL_SOURCE_NONE 0u
#define KESTREL_SOURCE_HOST 1u
#define KESTREL_SOURCE_DEVICE 2u

#define KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE (1u << 0)

#define KESTREL_FEATURE_TENSOR_CORE (1ULL << 0)
#define KESTREL_FEATURE_ASYNC_COPY (1ULL << 1)
#define KESTREL_FEATURE_TMA (1ULL << 2)
#define KESTREL_FEATURE_GRAPH (1ULL << 3)
#define KESTREL_FEATURE_P2P (1ULL << 4)
#define KESTREL_FEATURE_UNIFIED_MEMORY (1ULL << 5)
#define KESTREL_FEATURE_COLLECTIVE (1ULL << 6)
#define KESTREL_FEATURE_FP8 (1ULL << 7)
#define KESTREL_FEATURE_FP4 (1ULL << 8)
#define KESTREL_FEATURE_PINNED_HOST (1ULL << 9)

#define KESTREL_ROPE_FLAG_INTERLEAVED (1u << 0)
/* Optional input prevalidation flags (bit 1): the caller asserts the
 * device-data invariants documented on each op, letting backends skip the
 * device-to-host metadata readback and host validation. Backends that do not
 * implement the bit reject it; callers retry with the bit cleared. */
#define KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED (1u << 1)
#define KESTREL_ROPE_FLAG_SUPPORTED_MASK \
    (KESTREL_ROPE_FLAG_INTERLEAVED | KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED)
#define KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED (1u << 1)
#define KESTREL_KV_WRITE_FLAG_SUPPORTED_MASK \
    (KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED)
#define KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED (1u << 1)
#define KESTREL_EMBEDDING_FLAG_SUPPORTED_MASK \
    (KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED)
#define KESTREL_ATTENTION_FLAG_CAUSAL (1u << 0)
#define KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED (1u << 1)
#define KESTREL_ATTENTION_FLAG_SUPPORTED_MASK \
    (KESTREL_ATTENTION_FLAG_CAUSAL | KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED)
#define KESTREL_MOE_FLAG_NORM_TOPK_PROB (1u << 0)
#define KESTREL_TENSOR_FLAG_NONE 0u

typedef struct KestrelPlugin KestrelPlugin;
typedef struct KestrelContext KestrelContext;
typedef struct KestrelBuffer KestrelBuffer;
typedef struct KestrelHostBuffer KestrelHostBuffer;
typedef struct KestrelStream KestrelStream;
typedef struct KestrelEvent KestrelEvent;
typedef struct KestrelGraph KestrelGraph;
typedef struct KestrelPreparedWeight KestrelPreparedWeight;
typedef struct KestrelExpertPool KestrelExpertPool;

typedef struct KestrelQuantSchema {
    uint32_t struct_size;
    uint32_t kind;
    uint32_t storage_dtype;
    uint32_t scale_dtype;
    uint32_t zero_point_dtype;
    uint32_t group_size;
    uint32_t flags;
    uint32_t reserved0;
} KestrelQuantSchema;

typedef struct KestrelDataSource {
    uint32_t struct_size;
    uint32_t kind;
    const void *host_data;
    uint64_t host_bytes;
    KestrelBuffer *buffer;
    uint64_t byte_offset;
    uint64_t byte_length;
} KestrelDataSource;

/* Device tensor view. byte_offset is bytes from buffer start. shape/strides
 * hold logical dimensions and explicit element strides; rank <=
 * KESTREL_MAX_TENSOR_RANK. flags is KESTREL_TENSOR_FLAG_NONE or future bits. */
typedef struct KestrelTensorView {
    uint32_t struct_size;
    uint32_t dtype;
    KestrelQuantSchema quant;
    KestrelBuffer *buffer;
    uint64_t byte_offset;
    uint32_t rank;
    uint32_t flags;
    uint64_t shape[KESTREL_MAX_TENSOR_RANK];
    uint64_t strides[KESTREL_MAX_TENSOR_RANK];
} KestrelTensorView;

/* Neutral weight view with logical shape/strides and data/scale/zero-point
 * sources. prepare_weight converts it to plugin-private layout. */
typedef struct KestrelWeightView {
    uint32_t struct_size;
    uint32_t dtype;
    KestrelQuantSchema quant;
    uint32_t rank;
    uint32_t flags;
    uint64_t shape[KESTREL_MAX_TENSOR_RANK];
    uint64_t strides[KESTREL_MAX_TENSOR_RANK];
    KestrelDataSource data;
    KestrelDataSource scales;
    KestrelDataSource zero_points;
} KestrelWeightView;

/* Device capability report. memory_bandwidth_bytes_per_sec may be 0 (unknown).
 * dtype_mask uses KESTREL_DTYPE_BIT, quant_mask uses KESTREL_QUANT_BIT,
 * feature_mask uses KESTREL_FEATURE_*, concurrency_flags uses
 * KESTREL_CONCURRENCY_*. */
typedef struct KestrelDeviceCaps {
    uint32_t struct_size;
    uint32_t caps_version;
    char vendor[32];
    char device_name[128];
    char arch[32];
    uint32_t compute_major;
    uint32_t compute_minor;
    uint64_t vram_total_bytes;
    uint64_t vram_free_bytes;
    uint64_t memory_bandwidth_bytes_per_sec;
    uint32_t compute_units;
    uint32_t max_shared_mem_per_block;
    uint32_t warp_size;
    uint32_t concurrency_flags;
    uint64_t dtype_mask;
    uint64_t quant_mask;
    uint64_t feature_mask;
    uint32_t max_concurrency_hint;
    uint32_t reserved0;
} KestrelDeviceCaps;

/* Plugin description written by kestrel_plugin_query_v1. */
typedef struct KestrelPluginInfo {
    uint32_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t device_count;
    char name[64];
    char plugin_version[32];
    char vendor[32];
    char arch[32];
    uint64_t feature_mask;
    uint32_t reserved0;
    uint32_t reserved1;
} KestrelPluginInfo;

/* Extension vtable descriptor written by query_extension. The caller sets
 * struct_size to KESTREL_EXTENSION_INFO_SIZE (24); the plugin writes at most
 * min(caller struct_size, 24) bytes and sets struct_size to its full size,
 * version to the exact matched extension version, vtable to a plugin-owned
 * table valid for the plugin lifetime, vtable_size to the table byte size,
 * and reserved0 to 0. */
typedef struct KestrelExtensionInfo {
    uint32_t struct_size;
    uint32_t version;
    const void *vtable;
    uint32_t vtable_size;
    uint32_t reserved0;
} KestrelExtensionInfo;

/* token_ids: device UINT32 [num_tokens]; out: [num_tokens, hidden]; weight
 * logical shape [vocab, hidden]. flags accepts only
 * KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED (bit 1); other bits (including
 * bit 0) are rejected. With bit 1 the caller asserts every token_ids entry is
 * < weight.rows; the backend skips the device-to-host token readback. */
typedef struct KestrelEmbeddingArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelPreparedWeight *weight;
    KestrelTensorView token_ids;
    KestrelTensorView out;
} KestrelEmbeddingArgs;

/* input/out: [rows, hidden]; weight: [hidden]; in-place input == out allowed. */
typedef struct KestrelRmsNormArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView weight;
    KestrelTensorView out;
    float eps;
    uint32_t reserved0;
} KestrelRmsNormArgs;

/* out = a + b; identical dtype, shape, and layout. */
typedef struct KestrelAddArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView a;
    KestrelTensorView b;
    KestrelTensorView out;
} KestrelAddArgs;

/* input: [rows, 2*D] with gate in columns [0, D) and up in [D, 2*D);
 * out: [rows, D] = silu(gate) * up. */
typedef struct KestrelSiluMulArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView out;
} KestrelSiluMulArgs;

/* q updated in place: [num_tokens, num_q_heads, head_dim]; k updated in place:
 * [num_tokens, num_kv_heads, head_dim] or skipped when k.buffer == NULL.
 * positions: device UINT32 [num_tokens]. cos_sin_cache: device F32
 * [max_position, rotary_dim] with columns [0, rotary_dim/2) = cos and
 * [rotary_dim/2, rotary_dim) = sin. Only the first rotary_dim values of each
 * head rotate. flags accepts bit 0 (KESTREL_ROPE_FLAG_INTERLEAVED: pairs
 * (2i, 2i+1); default is NeoX split-half (i, i + rotary_dim/2)) and bit 1
 * (KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED); other bits are rejected. With bit 1
 * the caller asserts every positions entry is < max_position; the backend
 * skips the device-to-host positions readback/validation. */
typedef struct KestrelRopeArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k;
    KestrelTensorView positions;
    KestrelTensorView cos_sin_cache;
    uint32_t rotary_dim;
    uint32_t reserved0;
} KestrelRopeArgs;

/* k_cache/v_cache: [num_blocks, block_size, num_kv_heads, head_dim];
 * k/v: [num_tokens, num_kv_heads, head_dim]; slot_mapping: device INT32
 * [num_tokens], slot = block_idx * block_size + offset; negative slot skips.
 * flags accepts only KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED (bit 1); other
 * bits (including bit 0) are rejected. With bit 1 the caller asserts every
 * non-negative slot_mapping entry is < num_blocks * block_size; the backend
 * skips the device-to-host slot_mapping readback/validation. */
typedef struct KestrelKvWriteArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView k_cache;
    KestrelTensorView v_cache;
    KestrelTensorView k;
    KestrelTensorView v;
    KestrelTensorView slot_mapping;
} KestrelKvWriteArgs;

/* flags accepts bit 0 (KESTREL_ATTENTION_FLAG_CAUSAL: enables causal masking)
 * and bit 1 (KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED); other bits are
 * rejected. With bit 1 the caller asserts: for every sequence, query_len <=
 * seq_len <= block_table.shape[1] * block_size, query_lens sum to num_tokens
 * (prefill), decode has seq_len > 0 and num_tokens == num_seqs, and every
 * block_table entry used by seq_len is in [0, k_cache.shape[0]); the backend
 * skips the device-to-host metadata readback/validation.
 * q/out: [num_tokens, num_q_heads, head_dim], out non-overlapping with q.
 * k_cache/v_cache: [num_blocks, block_size, num_kv_heads, head_dim].
 * block_table: device INT32 [num_seqs, max_blocks_per_seq].
 * seq_lens: device UINT32 [num_seqs], total KV positions including new tokens.
 * query_lens: device UINT32 [num_seqs], required for prefill, ignored/absent
 * (buffer == NULL) for decode.
 * Prefill: causal token j of sequence s attends cached positions
 * <= seq_lens[s] - query_lens[s] + j. Decode: num_tokens == num_seqs, one
 * query per sequence, query_lens may have buffer == NULL.
 * sliding_window <= 0 disables; otherwise a token attends only the last W
 * positions including itself. num_q_heads is a multiple of num_kv_heads. */
typedef struct KestrelAttentionArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k_cache;
    KestrelTensorView v_cache;
    KestrelTensorView out;
    KestrelTensorView block_table;
    KestrelTensorView seq_lens;
    KestrelTensorView query_lens;
    float softmax_scale;
    int32_t sliding_window;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t reserved0;
    uint32_t reserved1;
} KestrelAttentionArgs;

/* a: [M, K]; weight logical [N, K] row-major; c: [M, N];
 * c = alpha * (A * W^T) + beta * c + bias. bias.buffer == NULL means absent,
 * otherwise bias is [N]; beta == 0 overwrites c. */
typedef struct KestrelGemmArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView a;
    KestrelPreparedWeight *weight;
    KestrelTensorView c;
    KestrelTensorView bias;
    float alpha;
    float beta;
    uint32_t reserved0;
    uint32_t reserved1;
} KestrelGemmArgs;

/* logits: [rows, vocab]; out_indices: device UINT32 [rows]; out_values:
 * optional device F32 [rows], absent when out_values.buffer == NULL. Ties
 * choose the lowest index; NaN logits are treated as -inf. */
typedef struct KestrelArgmaxArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView logits;
    KestrelTensorView out_indices;
    KestrelTensorView out_values;
} KestrelArgmaxArgs;

/* logits: [num_rows, vocab]; out_tokens: device UINT32 [num_rows].
 * temperatures/top_p/top_k/seeds/min_p are host arrays of length num_rows valid
 * for the call (non-NULL required, no nullable fallback): temperatures
 * >= 0 (0 = greedy argmax, ignores min_p); top_p in (0, 1] (1 disables); top_k
 * 0 disables; seeds are per-row deterministic hints; min_p finite in [0, 1]
 * (0 disables). For temperature T > 0 each non-NaN token has unnormalized
 * weight exp((logit - max_logit) / T) in f64; tokens whose logit equals
 * max_logit are always kept, and other tokens are kept when weight >= min_p
 * (min_p is applied before normalization and before top_k/top_p; NaN logits
 * are never kept). Samples softmax(logits / temperature) over the surviving
 * tokens after top_k/top_p filtering; invalid arguments return
 * KESTREL_ERR_INVALID_ARG. */
typedef struct KestrelSampleArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView logits;
    KestrelTensorView out_tokens;
    const float *temperatures;
    const float *top_p;
    const uint32_t *top_k;
    const uint64_t *seeds;
    uint32_t num_rows;
    uint32_t reserved0;
    const float *min_p;
} KestrelSampleArgs;

/*
 * MoE forward. flags bit 0 KESTREL_MOE_FLAG_NORM_TOPK_PROB renormalizes the
 * selected top-k probabilities to sum to 1; other bits are rejected with
 * KESTREL_ERR_INVALID_ARG.
 *
 * hidden: [T, hidden_size] compute dtype
 * out:    [T, hidden_size] compute dtype; must not alias hidden
 * router_weight: prepared logical [num_experts, hidden_size]
 * expert_gate_up: host-supplied array [num_experts] of prepared-weight
 *                 pointers; entry e has logical shape
 *                 [2*moe_intermediate_size, hidden_size] with gate rows in
 *                 the first half and up rows in the second half
 * expert_down: host-supplied array [num_experts] of prepared-weight pointers;
 *              entry e has logical shape [hidden_size, moe_intermediate_size]
 * shared_gate_up: optional (NULL = absent) prepared logical
 *                 [2*shared_intermediate_size, hidden_size], gate half first
 *                 and up half second; shared_gate_up and shared_down must be
 *                 both NULL or both non-NULL
 * shared_down: optional (NULL = absent) prepared logical
 *              [hidden_size, shared_intermediate_size]
 * shared_gate_weight: optional (NULL = absent) prepared logical
 *              [1, hidden_size] linear shared gate; allowed only when the
 *              shared gate/up/down weights are present
 * expert_gate_up/expert_down arrays are supplied by the host and remain
 * valid for the duration of the call; every entry and every required weight
 * pointer must be non-NULL and valid for this context.
 *
 * Semantics: router logits = hidden @ router_weight^T; softmax in FP32; pick
 * top-k probabilities; when flag bit 0 is set renormalize the selected
 * probabilities to sum to 1. Routed experts: for each token and each selected
 * expert e, compute gate_up = x @ W_e^T (split first I = gate, second I = up),
 * h = silu(gate) * up, y = h @ down_e^T, and add prob * y to out. Shared
 * experts: when shared weights are present, compute
 * shared_out = down(silu(gate_part) * up_part) from shared_gate_up; if
 * shared_gate_weight is present multiply shared_out by
 * sigmoid(shared_gate_weight @ x); add the result to out. Silu is the fixed
 * activation. All internal math is FP32; outputs are cast to the hidden/out
 * dtype.
 */
typedef struct KestrelMoeForwardArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hidden;
    KestrelTensorView out;
    KestrelPreparedWeight *router_weight;
    KestrelPreparedWeight *const *expert_gate_up;
    KestrelPreparedWeight *const *expert_down;
    KestrelPreparedWeight *shared_gate_up;
    KestrelPreparedWeight *shared_down;
    KestrelPreparedWeight *shared_gate_weight;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t moe_intermediate_size;
    uint32_t shared_intermediate_size;
    uint32_t hidden_size;
    uint32_t reserved0;
} KestrelMoeForwardArgs;

/*
 * Elementwise gated multiply. flags must be 0. value, gate, and out have the
 * same shape and compute dtype; out may alias value in place. Semantics:
 * out = value * sigmoid(gate) elementwise (FP32 internal math).
 */
typedef struct KestrelSigmoidMulArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView value;
    KestrelTensorView gate;
    KestrelTensorView out;
} KestrelSigmoidMulArgs;

/*
 * Generic top-k selection over logits rows. flags must be 0.
 * logits: [rows, vocab] F32/F16/BF16 (converted to F32 internally)
 * out_indices: [rows, k] UINT32
 * out_values: optional [rows, k] F32; absent when out_values.buffer == NULL
 * rows, vocab, k: dimensions; k > 0, k <= vocab, vocab > 0; rows may be 0.
 * Requires logits rank 2 shape [rows, vocab], out_indices rank 2 shape
 * [rows, k], and optional out_values rank 2 shape [rows, k] with F32 dtype.
 * Outputs must not overlap logits or each other.
 *
 * Semantics: for each row select the k largest logits in descending order.
 * Ties (numerically equal values, including equal -0.0 and 0.0) choose the
 * smaller token id first. NaN logits are treated as -infinity and are emitted
 * as -infinity when selected. out_values stores the selected F32 values when
 * present. T == 0 rows succeed without writing output.
 */
typedef struct KestrelTopkArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView logits;
    KestrelTensorView out_indices;
    KestrelTensorView out_values;
    uint32_t rows;
    uint32_t vocab;
    uint32_t k;
    uint32_t reserved0;
} KestrelTopkArgs;

/*
 * Host-side quantized expert matrix descriptor. POD in-struct used by
 * expert_pool_upload for one expert's gate_up and down matrices. struct_size
 * must be sizeof(KestrelHostQuantMatrix) (64 bytes). fields:
 *
 * quant_kind selects one of the canonical quantized or native block layouts:
 * - KESTREL_QUANT_BLOCK_SCALED (W4 group-32): group_size must be 32, rows and
 *   cols must be positive, cols divisible by 32; data holds rows*cols/2 bytes
 *   of packed signed INT4 (canonical row-major group order, even element low
 *   nibble, odd element high nibble), scales holds rows*(cols/32)*2 bytes of
 *   little-endian binary16 group scales. Storage dtype INT4, scale dtype F16.
 * - KESTREL_QUANT_PER_CHANNEL (W8 int8): group_size must be 0, rows and cols
 *   must be positive; data holds rows*cols bytes of signed INT8 in row-major
 *   order, scales holds rows*2 bytes of little-endian binary16 per-row
 *   scales. Storage dtype INT8, scale dtype F16.
 * - Native GGUF/MX kinds (KESTREL_QUANT_GGUF_*, KESTREL_QUANT_MXFP4,
 *   KESTREL_QUANT_MXFP8_E4M3, KESTREL_QUANT_MXFP8_E5M2): group_size must equal
 *   the format's block_elements (32 or 256), rows and cols must be positive
 *   with cols divisible by block_elements; data holds rows*(cols/block_elements)
 *   raw blocks in row-major order (block_bytes as documented for the native
 *   weight layouts above). Scales are embedded in the raw blocks: scales_bytes
 *   must be 0 and scales may be NULL (any non-NULL pointer is ignored). The
 *   storage/scale dtypes follow the native weight layout (UINT8 / UNKNOWN).
 *
 * data_bytes/scales_bytes must equal the exact byte counts above; data must be
 * a non-NULL host pointer valid for the duration of the expert_pool_upload or
 * expert_pool_upload_batch call only (the plugin must not retain it after
 * returning), and scales must be non-NULL when scales_bytes > 0 and may be
 * NULL when scales_bytes == 0. cache_key is a model-owned key identifying the
 * source weights for caching/deduplication; gate_up and down of the same expert
 * may share the same key. reserved0 must be 0.
 */
typedef struct KestrelHostQuantMatrix {
    uint32_t struct_size;
    uint32_t quant_kind;
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;
    uint32_t reserved0;
    uint64_t cache_key;
    const void *data;
    const void *scales;
    uint64_t data_bytes;
    uint64_t scales_bytes;
} KestrelHostQuantMatrix;

/*
 * One entry in the expert_pool_upload_batch array: uploads one expert's
 * gate_up and down matrices into `slot`. struct_size must be
 * sizeof(KestrelExpertUpload) (136 bytes). The nested gate_up/down descriptors
 * follow the KestrelHostQuantMatrix rules above and the pool layout rules of
 * expert_pool_upload. Every upload in a batch must target a distinct slot;
 * duplicate slots are rejected with KESTREL_ERR_INVALID_ARG. The array and all
 * host descriptor pointers are valid only for the duration of the
 * expert_pool_upload_batch call.
 */
typedef struct KestrelExpertUpload {
    uint32_t struct_size;
    uint32_t slot;
    KestrelHostQuantMatrix gate_up;
    KestrelHostQuantMatrix down;
} KestrelExpertUpload;

/*
 * MoE router selection. flags bit 0 KESTREL_MOE_FLAG_NORM_TOPK_PROB
 * renormalizes the selected top-k probabilities to sum to 1; other bits are
 * rejected with KESTREL_ERR_INVALID_ARG. flags = 0 leaves the softmax
 * probabilities unchanged.
 *
 * hidden:          [T, hidden_size] compute dtype
 * router_weight:   prepared logical [num_experts, hidden_size]
 * selected_idx:    device UINT32 [T, top_k]
 * selected_prob:   device F32 [T, top_k]
 * num_experts, top_k, hidden_size: geometry; num_experts > 0, 0 < top_k <=
 *                  num_experts, hidden_size > 0. T may be 0; T == 0 succeeds
 *                  without writing the output views.
 *
 * Semantics: router logits = hidden @ router_weight^T in FP32 over all
 * num_experts experts; probs = softmax(logits) in FP32; select top_k experts
 * in descending probability order with the lower expert id winning ties;
 * when flag bit 0 is set renormalize the selected top-k probabilities to sum
 * to 1. Write the selected expert ids to selected_idx and their probabilities
 * to selected_prob. Invalid dimensions, dtypes, flags, shapes, null required
 * pointers, or views belonging to another context return
 * KESTREL_ERR_INVALID_ARG.
 */
typedef struct KestrelMoeRouteArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hidden;
    KestrelPreparedWeight *router_weight;
    KestrelTensorView selected_idx;
    KestrelTensorView selected_prob;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t reserved0;
} KestrelMoeRouteArgs;

/*
 * MoE forward with tiered/cached expert slots. flags must be 0
 * (nonzero returns KESTREL_ERR_INVALID_ARG).
 *
 * hidden:      [T, hidden_size] compute dtype
 * out:         [T, hidden_size] compute dtype; same dtype as hidden and must
 *              not alias hidden
 * selected_idx: device UINT32 [T, top_k] (expert ids from moe_route)
 * selected_prob: device F32 [T, top_k] (matching probabilities)
 * expert_slots: device UINT32 [num_experts]; expert_slots[e] is either
 *              UINT32_MAX (expert e is missing from the pool) or a slot index
 *              < max_slots of the pool's expert_pool_create call
 * pool:        non-NULL KestrelExpertPool created on the same context; its
 *              layout must satisfy gate_up_rows == 2 * moe_intermediate_size,
 *              gate_up_cols == hidden_size, down_rows == hidden_size,
 *              down_cols == moe_intermediate_size; its quant kind is the
 *              canonical W4 group-32, W8 per-channel, or native GGUF/MX
 *              layout selected at create. Layout mismatch returns
 *              KESTREL_ERR_INVALID_ARG.
 * shared_gate_up: optional (NULL = absent) prepared logical
 *              [2*shared_intermediate_size, hidden_size], gate half first and
 *              up half second
 * shared_down: optional (NULL = absent) prepared logical
 *              [hidden_size, shared_intermediate_size]
 * shared_gate_weight: optional (NULL = absent) prepared logical
 *              [1, hidden_size] linear shared gate
 * shared_gate_up and shared_down must be both NULL or both non-NULL, and
 * shared_gate_weight requires both (same pairing rules as moe_forward).
 * Shared weights may be prepared dense or canonical/native quantized.
 * num_experts, top_k, moe_intermediate_size, shared_intermediate_size,
 * hidden_size: geometry; num_experts > 0, 0 < top_k <= num_experts,
 * moe_intermediate_size > 0, hidden_size > 0, and shared_intermediate_size
 * > 0 when shared weights are present. T may be 0; T == 0 succeeds without
 * writing out. reserved0 must be 0.
 *
 * Semantics: all internal math is FP32. out = shared_expert(hidden) when
 * shared weights are present, following KestrelMoeForwardArgs shared
 * semantics exactly: shared_out = down(silu(gate_part) * up_part) from
 * shared_gate_up, multiplied elementwise by sigmoid(shared_gate_weight @ x)
 * when shared_gate_weight is present; then add, for every token t in [0, T)
 * and rank r in [0, top_k), when slot = expert_slots[selected_idx[t, r]] is
 * not UINT32_MAX and slot < max_slots:
 *   out[t] += selected_prob[t, r] * expert_slot(slot)(hidden[t])
 * where expert_slot(slot) computes gate = x @ W_gate_up[slot]^T (first
 * moe_intermediate_size rows gate, second half up), h = silu(gate) * up,
 * and y = h @ W_down[slot]^T, with the pool's canonical W4/W8 or native
 * GGUF/MX quantized weights decoded per the canonical layouts above.
 * Tokens/ranks whose
 * expert_slots entry is UINT32_MAX are skipped and contribute zero (the host
 * fallback path adds missing experts). The pool and any uploaded slots must
 * not be mutated concurrently with the call; uploads are ordered on the same
 * stream before the forward call. Null required pointers, invalid flags,
 * shapes/dtypes, foreign-context handles, unpaired shared weights, or a pool
 * layout mismatch return KESTREL_ERR_INVALID_ARG.
 */
typedef struct KestrelMoeForwardCachedArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hidden;
    KestrelTensorView out;
    KestrelTensorView selected_idx;
    KestrelTensorView selected_prob;
    KestrelTensorView expert_slots;
    KestrelPreparedWeight *shared_gate_up;
    KestrelPreparedWeight *shared_down;
    KestrelPreparedWeight *shared_gate_weight;
    KestrelExpertPool *pool;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t moe_intermediate_size;
    uint32_t shared_intermediate_size;
    uint32_t hidden_size;
    uint32_t reserved0;
} KestrelMoeForwardCachedArgs;

/*
 * Versioned dispatch table. All entries return KestrelStatus; a NULL function
 * pointer means the optional entry is unavailable.
 *
 * Layout (little-endian offsets): the 16-byte header (struct_size, abi_major,
 * abi_minor, reserved0) is followed by 48 function pointers. The base entries
 * are plugin_release (16) through sample (280), plus query_extension (288),
 * completing 296 bytes through query_extension. All 34 base entries and
 * query_extension must be non-null when the plugin opens. The eight optional
 * generic entries are sigmoid_mul (296), topk (304), moe_forward (312),
 * moe_route (320), expert_pool_create (328), expert_pool_destroy (336),
 * expert_pool_upload (344), and moe_forward_cached (352), ending at 360 bytes;
 * the four optional graph entries are stream_begin_capture (360),
 * stream_end_capture (368), graph_launch (376), and graph_destroy (384),
 * completing 392 bytes; the optional tail entry expert_pool_upload_batch (392)
 * completes the v1.0 layout at KESTREL_BACKEND_API_SIZE = 400 bytes. Optional
 * generic, graph, and batch entries may be NULL; callers that require them
 * must check or return KESTREL_ERR_UNSUPPORTED. A plugin that implements graph
 * capture should advertise KESTREL_FEATURE_GRAPH and provide all four graph
 * entries together.
 *
 * query_extension(plugin, name, want_version, out): looks up a model-owned
 * extension vtable by exact NUL-terminated name and exact version. The caller
 * sets out->struct_size = KESTREL_EXTENSION_INFO_SIZE (24) and out->reserved0
 * = 0. On success the plugin writes at most min(out->struct_size, 24) bytes of
 * KestrelExtensionInfo with struct_size, matched version, vtable pointer valid
 * for the plugin lifetime, vtable_size (bytes), and reserved0 = 0; it never
 * writes past min(out->struct_size, 24) bytes. Unknown name or version returns
 * KESTREL_ERR_UNSUPPORTED. Null plugin, name, or out returns
 * KESTREL_ERR_INVALID_ARG.
 *
 * Graph entries (all optional):
 * stream_begin_capture(context, stream): starts capture on stream. Subsequent
 *   ops enqueued on stream are recorded into a graph instead of executing.
 *   context and stream must be non-NULL and belong to the same context; stream
 *   must not already be capturing. Null/foreign handles or an already
 *   capturing stream return KESTREL_ERR_INVALID_ARG. Capture failure leaves the
 *   stream usable. The caller must end capture with stream_end_capture.
 * stream_end_capture(context, stream, out): ends capture on stream, instantiates
 *   the recorded work, and writes a new plugin-owned KestrelGraph handle to
 *   *out. out must be non-NULL; *out is set to NULL on entry/failure. context
 *   and stream must be non-NULL and belong to the same context; stream must be
 *   capturing; null/foreign handles or a non-capturing stream return
 *   KESTREL_ERR_INVALID_ARG. If capture was invalidated or graph instantiation
 *   fails, returns an error status, leaves *out NULL, ends the capture, and
 *   leaves the stream usable for normal operation. Callers must destroy the
 *   returned graph with graph_destroy before destroying its context. Capture
 *   begin/end must happen on the same host thread.
 * graph_launch(context, stream, graph): asynchronously re-enqueues the captured
 *   graph on stream. context and stream must belong to the same context, graph
 *   must be a live graph created on context, and stream must not be capturing.
 *   Null/foreign handles, a graph from another context, or a capturing stream
 *   return KESTREL_ERR_INVALID_ARG. A graph may be launched repeatedly; the
 *   launched work uses the current contents of buffers captured by reference.
 * graph_destroy(graph): releases graph and its instantiated resources. NULL or
 *   an invalid graph handle returns KESTREL_ERR_INVALID_ARG. Callers must
 *   release all graphs before destroying their owning context.
 * If a graph entry pointer is NULL, calling that operation returns
 * KESTREL_ERR_UNSUPPORTED.
 *
 * Expert pool entries:
 * expert_pool_create(context, max_slots, gate_up_rows, gate_up_cols,
 *   down_rows, down_cols, quant_kind, group_size, out): creates a pool with
 *   max_slots slots (max_slots may be 0). Dimensions must be positive.
 *   quant_kind = KESTREL_QUANT_BLOCK_SCALED requires group_size = 32 and both
 *   cols divisible by 32; quant_kind = KESTREL_QUANT_PER_CHANNEL requires
 *   group_size = 0. Native GGUF/MX quant kinds require group_size equal to
 *   their block_elements (32 or 256) and both cols divisible by block_elements.
 *   Returns KESTREL_ERR_INVALID_ARG for null required
 *   pointers or invalid dimensions/layout, KESTREL_ERR_OUT_OF_MEMORY on
 *   allocation failure. out receives a new plugin-owned handle with
 *   *out = NULL on failure.
 * expert_pool_destroy(pool): destroys the pool and all matrices stored in it.
 *   The pool must belong to a live context; callers must synchronize any
 *   stream operations that reference the pool first. NULL returns
 *   KESTREL_ERR_INVALID_ARG.
 * expert_pool_upload(context, stream, pool, slot, gate_up, down): uploads one
 *   expert's canonical quantized/native block matrices into slot (slot <
 *   max_slots). context/stream/pool/gate_up/down must be non-NULL and belong
 *   to the same context; gate_up/down descriptors must match the pool layout,
 *   kind and exact data/scales byte counts, with non-NULL host data and nonzero
 *   data bytes; scales must be non-NULL when scales_bytes > 0 and may be NULL
 *   for native kinds (scales_bytes == 0). Descriptor host memory is only valid
 *   during this call. Returns
 *   KESTREL_ERR_INVALID_ARG on any mismatch, KESTREL_ERR_UNSUPPORTED if the
 *   plugin does not support the pool's quant kind/operation, or
 *   KESTREL_ERR_DEVICE/KESTREL_ERR_INTERNAL on execution failure.
 * expert_pool_upload_batch(context, stream, pool, uploads, count): batched
 *   upload as the optional tail entry. context/stream/pool must be
 *   non-NULL and belong to the same context; validation of the context/stream/
 *   pool occurs even when count == 0. count == 0 succeeds as a no-op (uploads
 *   may be NULL). When count > 0, uploads must be non-NULL and every entry must
 *   pass the same checks as expert_pool_upload (struct_size >=
 *   sizeof(KestrelExpertUpload), slot < max_slots, matching gate_up/down
 *   descriptors, host pointers) plus distinct slots: duplicate slots return
 *   KESTREL_ERR_INVALID_ARG. Every entry is validated before any side effect is
 *   issued, so a validation error leaves all device slots unchanged. On success
 *   all entries are uploaded; plugins may issue all host-to-device copies and
 *   synchronize the stream once before returning. Host descriptor memory is
 *   valid only during this call. NULL uploads when count > 0 or invalid entry
 *   metadata returns KESTREL_ERR_INVALID_ARG; unsupported pool quant kind returns
 *   KESTREL_ERR_UNSUPPORTED. On runtime/device failure the plugin drains or
 *   synchronizes the stream before returning KESTREL_ERR_DEVICE/KESTREL_ERR_INTERNAL,
 *   and device slots may be partially updated (runtime failures are not
 *   all-or-nothing). A NULL vtable entry returns KESTREL_ERR_UNSUPPORTED.
 * moe_route(context, stream, args): router top-k selection as documented on
 *   KestrelMoeRouteArgs.
 * moe_forward_cached(context, stream, args): shared + cached-slot MoE forward
 *   as documented on KestrelMoeForwardCachedArgs.
 */
typedef struct KestrelBackendApi {
    uint32_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t reserved0;
    KestrelStatus (*plugin_release)(KestrelPlugin *plugin);
    KestrelStatus (*plugin_device_count)(KestrelPlugin *plugin, uint32_t *out_count);
    KestrelStatus (*plugin_device_caps)(KestrelPlugin *plugin, uint32_t device_index,
                                       KestrelDeviceCaps *out);
    KestrelStatus (*context_create)(KestrelPlugin *plugin, uint32_t device_index,
                                   KestrelContext **out);
    KestrelStatus (*context_destroy)(KestrelContext *context);
    KestrelStatus (*buffer_alloc)(KestrelContext *context, uint64_t bytes,
                                 KestrelBuffer **out);
    KestrelStatus (*buffer_free)(KestrelBuffer *buffer);
    KestrelStatus (*pinned_host_alloc)(KestrelContext *context, uint64_t bytes,
                                      KestrelHostBuffer **out, void **out_ptr);
    KestrelStatus (*pinned_host_free)(KestrelHostBuffer *buffer);
    KestrelStatus (*stream_create)(KestrelContext *context, KestrelStream **out);
    KestrelStatus (*stream_destroy)(KestrelStream *stream);
    KestrelStatus (*stream_sync)(KestrelStream *stream);
    KestrelStatus (*event_create)(KestrelContext *context, KestrelEvent **out);
    KestrelStatus (*event_destroy)(KestrelEvent *event);
    KestrelStatus (*event_record)(KestrelEvent *event, KestrelStream *stream);
    KestrelStatus (*stream_wait_event)(KestrelStream *stream, KestrelEvent *event);
    KestrelStatus (*event_elapsed_ns)(KestrelEvent *start, KestrelEvent *end,
                                     uint64_t *out_ns);
    KestrelStatus (*copy_h2d)(KestrelStream *stream, const void *src,
                             KestrelBuffer *dst, uint64_t dst_offset,
                             uint64_t bytes);
    KestrelStatus (*copy_d2h)(KestrelStream *stream, KestrelBuffer *src,
                             uint64_t src_offset, void *dst, uint64_t bytes);
    KestrelStatus (*copy_d2d)(KestrelStream *stream, KestrelBuffer *dst,
                             uint64_t dst_offset, KestrelBuffer *src,
                             uint64_t src_offset, uint64_t bytes);
    KestrelStatus (*memset_bytes)(KestrelStream *stream, KestrelBuffer *dst,
                                 uint64_t dst_offset, uint32_t value,
                                 uint64_t bytes);
    KestrelStatus (*prepare_weight)(KestrelContext *context,
                                   const KestrelWeightView *weight,
                                   KestrelPreparedWeight **out);
    KestrelStatus (*prepared_weight_destroy)(KestrelPreparedWeight *weight);
    KestrelStatus (*embedding_lookup)(KestrelContext *context, KestrelStream *stream,
                                     const KestrelEmbeddingArgs *args);
    KestrelStatus (*rms_norm)(KestrelContext *context, KestrelStream *stream,
                             const KestrelRmsNormArgs *args);
    KestrelStatus (*add)(KestrelContext *context, KestrelStream *stream,
                        const KestrelAddArgs *args);
    KestrelStatus (*silu_and_mul)(KestrelContext *context, KestrelStream *stream,
                                 const KestrelSiluMulArgs *args);
    KestrelStatus (*rope)(KestrelContext *context, KestrelStream *stream,
                         const KestrelRopeArgs *args);
    KestrelStatus (*kv_cache_write)(KestrelContext *context, KestrelStream *stream,
                                   const KestrelKvWriteArgs *args);
    KestrelStatus (*paged_attention_prefill)(KestrelContext *context,
                                            KestrelStream *stream,
                                            const KestrelAttentionArgs *args);
    KestrelStatus (*paged_attention_decode)(KestrelContext *context,
                                           KestrelStream *stream,
                                           const KestrelAttentionArgs *args);
    KestrelStatus (*gemm)(KestrelContext *context, KestrelStream *stream,
                         const KestrelGemmArgs *args);
    KestrelStatus (*argmax)(KestrelContext *context, KestrelStream *stream,
                           const KestrelArgmaxArgs *args);
    KestrelStatus (*sample)(KestrelContext *context, KestrelStream *stream,
                           const KestrelSampleArgs *args);
    KestrelStatus (*query_extension)(KestrelPlugin *plugin, const char *name,
                                    uint32_t want_version,
                                    KestrelExtensionInfo *out);
    KestrelStatus (*sigmoid_mul)(KestrelContext *context, KestrelStream *stream,
                                const KestrelSigmoidMulArgs *args);
    KestrelStatus (*topk)(KestrelContext *context, KestrelStream *stream,
                         const KestrelTopkArgs *args);
    KestrelStatus (*moe_forward)(KestrelContext *context, KestrelStream *stream,
                                const KestrelMoeForwardArgs *args);
    KestrelStatus (*moe_route)(KestrelContext *context, KestrelStream *stream,
                              const KestrelMoeRouteArgs *args);
    KestrelStatus (*expert_pool_create)(KestrelContext *context, uint32_t max_slots,
                                       uint32_t gate_up_rows, uint32_t gate_up_cols,
                                       uint32_t down_rows, uint32_t down_cols,
                                       uint32_t quant_kind, uint32_t group_size,
                                       KestrelExpertPool **out);
    KestrelStatus (*expert_pool_destroy)(KestrelExpertPool *pool);
    KestrelStatus (*expert_pool_upload)(KestrelContext *context,
                                       KestrelStream *stream,
                                       KestrelExpertPool *pool, uint32_t slot,
                                       const KestrelHostQuantMatrix *gate_up,
                                       const KestrelHostQuantMatrix *down);
    KestrelStatus (*moe_forward_cached)(KestrelContext *context,
                                       KestrelStream *stream,
                                       const KestrelMoeForwardCachedArgs *args);
    KestrelStatus (*stream_begin_capture)(KestrelContext *context,
                                         KestrelStream *stream);
    KestrelStatus (*stream_end_capture)(KestrelContext *context,
                                       KestrelStream *stream,
                                       KestrelGraph **out);
    KestrelStatus (*graph_launch)(KestrelContext *context, KestrelStream *stream,
                                 KestrelGraph *graph);
    KestrelStatus (*graph_destroy)(KestrelGraph *graph);
    KestrelStatus (*expert_pool_upload_batch)(
        KestrelContext *context, KestrelStream *stream, KestrelExpertPool *pool,
        const KestrelExpertUpload *uploads, uint64_t count);
} KestrelBackendApi;

typedef KestrelStatus (*KestrelPluginQueryV1Fn)(uint32_t want_major,
                                              uint32_t want_minor,
                                              KestrelPluginInfo *out);
typedef KestrelStatus (*KestrelPluginOpenV1Fn)(uint32_t abi_major,
                                             uint32_t abi_minor,
                                             const KestrelPluginInfo *info,
                                             KestrelPlugin **plugin_out,
                                             const KestrelBackendApi **api_out);

/*
 * Plugin entry points.
 *
 * Query: requires want_major == 1 and want_minor == 0. Any other version
 * returns KESTREL_ERR_UNSUPPORTED. Null out or
 * out->struct_size < sizeof(KestrelPluginInfo) (192 bytes) returns
 * KESTREL_ERR_INVALID_ARG. On success writes out with abi_major = 1,
 * abi_minor = 0, device_count >= 1, feature_mask, and NUL-terminated UTF-8
 * name/plugin_version/vendor/arch.
 *
 * Open: requires abi_major == 1 and abi_minor == 0; any other version returns
 * KESTREL_ERR_UNSUPPORTED. Requires
 * non-null info with info->struct_size >= sizeof(KestrelPluginInfo) (192 bytes);
 * null pointers or a too-small info struct return KESTREL_ERR_INVALID_ARG.
 * info->abi_major must equal 1 and info->abi_minor must equal 0; a mismatched
 * info version returns KESTREL_ERR_UNSUPPORTED. On success returns a plugin
 * instance and its full v1.0 vtable with api->struct_size >=
 * KESTREL_BACKEND_API_SIZE (400 bytes), api->abi_major = 1, and
 * api->abi_minor = 0. Required output pointers null return
 * KESTREL_ERR_INVALID_ARG.
 */
KESTREL_BACKEND_API KestrelStatus kestrel_plugin_query_v1(uint32_t want_major,
                                                       uint32_t want_minor,
                                                       KestrelPluginInfo *out);
KESTREL_BACKEND_API KestrelStatus kestrel_plugin_open_v1(
    uint32_t abi_major, uint32_t abi_minor, const KestrelPluginInfo *info,
    KestrelPlugin **plugin_out, const KestrelBackendApi **api_out);

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_BACKEND_V1_H */