#ifndef KESTREL_NVIDIA_TYPES_H
#define KESTREL_NVIDIA_TYPES_H

#include "kestrel_backend_v1.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

namespace kestrel_nvidia {

constexpr uint64_t kMagicPlugin = 0x504C5547494E5631ull;
constexpr uint64_t kMagicContext = 0x4354585456310002ull;
constexpr uint64_t kMagicBuffer = 0x4255464656310003ull;
constexpr uint64_t kMagicHostBuffer = 0x484F535456310004ull;
constexpr uint64_t kMagicStream = 0x5354524D56310005ull;
constexpr uint64_t kMagicEvent = 0x45564E5456310006ull;
constexpr uint64_t kMagicWeight = 0x5745494756310007ull;
constexpr uint64_t kMagicExpertPool = 0x4558505456310008ull;
constexpr uint64_t kMagicGraph = 0x4752415048563109ull;

constexpr const char* kPluginName = "kestrel-backend-nvidia";
constexpr const char* kPluginVersion = "1.0.0";
constexpr const char* kPluginVendor = "nvidia";
#ifndef KESTREL_NVIDIA_ARCH_STR
#error "KESTREL_NVIDIA_ARCH_STR must be defined by the build (use plugins/nvidia/build.sh or pass -DKESTREL_NVIDIA_ARCH_STR=\"sm_XX\")"
#endif
constexpr const char* kPluginArch = KESTREL_NVIDIA_ARCH_STR;
constexpr uint64_t kPluginFeatureMask =
    KESTREL_FEATURE_ASYNC_COPY | KESTREL_FEATURE_PINNED_HOST |
    KESTREL_FEATURE_GRAPH;

/* Logical weight descriptor shared by host launchers and CUDA kernels.
 * values is the dense f32 device buffer for KESTREL_QUANT_NONE; qdata/scales
 * are device buffers for canonical quantized / native / NVFP4 layouts.
 * For KESTREL_QUANT_NVFP4, scales points to E4M3 group scales only (uint8_t
 * bytes via reinterpret_cast), and global_scale holds the effective F32
 * global scale. */
struct WeightDesc {
    const float* values;
    const uint8_t* qdata;
    const uint16_t* scales;
    uint32_t kind;
    uint32_t group_size;
    float global_scale;
};

/* Device-visible expert pool layout; mirrors KestrelExpertPool fields without
 * host metadata. Slot weights are quantized matrices stored contiguously per
 * slot. For NVFP4, device scale buffers hold E4M3 bytes only per slot
 * (`*_scale_bytes` stride) while per-slot effective global scales live in
 * `*_global_scales` device float arrays. */
struct ExpertPoolKernelDesc {
    const uint8_t* gate_up_data;
    const uint8_t* gate_up_scales;
    const uint8_t* down_data;
    const uint8_t* down_scales;
    uint64_t gate_up_data_bytes;
    uint64_t gate_up_scale_bytes;
    uint64_t down_data_bytes;
    uint64_t down_scale_bytes;
    uint32_t max_slots;
    uint32_t quant_kind;
    uint32_t group_size;
    const float* gate_up_global_scales;
    const float* down_global_scales;
};

template <typename T>
inline KestrelStatus guarded(T&& body) {
    try {
        return static_cast<KestrelStatus>(body());
    } catch (const std::bad_alloc&) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return KESTREL_ERR_INTERNAL;
    }
}

inline bool read_magic(const void* ptr, uint64_t* out) {
    if (ptr == nullptr) {
        return false;
    }
    std::memcpy(out, ptr, sizeof(*out));
    return true;
}

template <typename T>
inline bool validate_magic(const T* ptr, uint64_t expected) {
    uint64_t magic = 0;
    return read_magic(static_cast<const void*>(ptr), &magic) && magic == expected;
}

inline KestrelStatus cuda_to_status(cudaError_t error) {
    if (error == cudaSuccess) {
        return KESTREL_OK;
    }
    /* Consume the runtime error state so a later launch check is not polluted. */
    (void)cudaGetLastError();
    if (error == cudaErrorMemoryAllocation) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    if (error == cudaErrorInvalidValue) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_ERR_DEVICE;
}

inline KestrelStatus check_kernel_launch() {
    return cuda_to_status(cudaGetLastError());
}

}  // namespace kestrel_nvidia

/* Complete the opaque ABI handle types inside the shared library. */
struct KestrelPlugin {
    uint64_t magic = 0;
    uint32_t device_count = 0;
};

struct KestrelContext {
    uint64_t magic = 0;
    int device_index = 0;
};

struct KestrelBuffer {
    uint64_t magic = 0;
    KestrelContext* context = nullptr;
    void* device_ptr = nullptr;
    uint64_t bytes = 0;
};

struct KestrelHostBuffer {
    uint64_t magic = 0;
    KestrelContext* context = nullptr;
    void* host_ptr = nullptr;
    uint64_t bytes = 0;
};

struct KestrelMoeTableCacheEntry {
    void* gate_device = nullptr;
    void* down_device = nullptr;
    size_t gate_bytes = 0;
    size_t down_bytes = 0;
    uint32_t mode = 0;
    uint64_t key_hash = 0;
    std::vector<uint8_t> gate_key;
    std::vector<uint8_t> down_key;
};

/* Captured graphs reference stream workspace and MoE table cache buffers;
 * callers must not replay after workspace growth or weight/pool destruction. */
struct KestrelMistral5MoeTableCacheEntry {
    void* device = nullptr;
    size_t bytes = 0;
    uint64_t key_hash = 0;
    std::vector<uint8_t> key;
};

struct KestrelStream {
    uint64_t magic = 0;
    KestrelContext* context = nullptr;
    cudaStream_t cuda_stream = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    std::atomic<bool> capturing{false};
    mutable std::atomic<uint64_t> api_seq{0};
    uint64_t hc_stats_seq = 0;
    const void* hc_stats_input = nullptr;
    const void* hc_stats_workspace = nullptr;
    uint64_t hc_stats_tokens = 0;
    uint32_t hc_stats_dtype = 0;
    bool hc_stats_valid = false;
    std::mutex mutex;
    std::vector<KestrelMoeTableCacheEntry> moe_tables;
    std::vector<KestrelMistral5MoeTableCacheEntry> mistral5_moe_tables;
};

struct KestrelEvent {
    uint64_t magic = 0;
    KestrelContext* context = nullptr;
    cudaEvent_t cuda_event = nullptr;
    bool recorded = false;
    uint64_t record_seq = 0;
};

struct KestrelGraph {
    uint64_t magic = 0;
    KestrelContext* context = nullptr;
    cudaGraphExec_t exec = nullptr;
};

struct KestrelPreparedWeight {
    uint64_t magic = 0;
    KestrelContext* context = nullptr;
    uint32_t dtype = 0;
    uint32_t kind = 0;       /* KESTREL_QUANT_NONE or canonical quantized kind */
    uint32_t group_size = 0; /* 32 W4, 0 W8, 16 NVFP4, block elements native */
    uint64_t rows = 0;
    uint64_t cols = 0;
    float* values = nullptr; /* device-resident f32 dense [rows, cols] */
    void* qdata = nullptr;   /* device-resident quantized data bytes */
    uint16_t* scales = nullptr; /* device-resident f16 scales or E4M3 bytes */
    float global_scale = 0.0f;  /* NVFP4 effective global scale */
};

struct KestrelExpertPool {
    uint64_t magic = 0;
    KestrelContext* context = nullptr;
    uint32_t max_slots = 0;
    uint32_t quant_kind = 0;
    uint32_t group_size = 0;
    uint32_t reserved0 = 0;
    uint64_t gate_up_rows = 0;
    uint64_t gate_up_cols = 0;
    uint64_t down_rows = 0;
    uint64_t down_cols = 0;
    uint64_t gate_up_data_bytes = 0;
    uint64_t gate_up_scale_bytes = 0;
    uint64_t down_data_bytes = 0;
    uint64_t down_scale_bytes = 0;
    void* gate_up_data = nullptr;   /* [max_slots * gate_up_data_bytes] */
    void* gate_up_scales = nullptr; /* [max_slots * gate_up_scale_bytes] */
    void* down_data = nullptr;      /* [max_slots * down_data_bytes] */
    void* down_scales = nullptr;    /* [max_slots * down_scale_bytes] */
    float* gate_up_global_scales = nullptr; /* NVFP4 [max_slots] */
    float* down_global_scales = nullptr;    /* NVFP4 [max_slots] */
};

namespace kestrel_nvidia {

inline KestrelStatus validate_plugin(const KestrelPlugin* plugin) {
    return validate_magic(plugin, kMagicPlugin) ? KESTREL_OK : KESTREL_ERR_INVALID_ARG;
}

inline KestrelStatus validate_context(const KestrelContext* context) {
    return validate_magic(context, kMagicContext) ? KESTREL_OK
                                                  : KESTREL_ERR_INVALID_ARG;
}

inline KestrelStatus validate_context_stream(const KestrelContext* context,
                                            const KestrelStream* stream) {
    if (!validate_magic(context, kMagicContext) ||
        !validate_magic(stream, kMagicStream)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (stream->context != context) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const_cast<KestrelStream*>(stream)->api_seq.fetch_add(
        1, std::memory_order_relaxed);
    return KESTREL_OK;
}

inline bool is_stream_capturing(const KestrelStream* stream) {
    return stream != nullptr &&
           stream->capturing.load(std::memory_order_acquire);
}

inline KestrelStatus validate_context_buffer(const KestrelContext* context,
                                            const KestrelBuffer* buffer) {
    if (!validate_magic(context, kMagicContext) ||
        !validate_magic(buffer, kMagicBuffer)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (buffer->context != context) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

inline KestrelStatus validate_context_expert_pool(
    const KestrelContext* context,
    const KestrelExpertPool* pool) {
    if (!validate_magic(pool, kMagicExpertPool)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (pool->context != context) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

inline KestrelStatus validate_context_graph(const KestrelContext* context,
                                           const KestrelGraph* graph) {
    if (!validate_magic(graph, kMagicGraph)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (graph->context != context) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

inline KestrelStatus activate_context(const KestrelContext* context) {
    cudaError_t error = cudaSetDevice(context->device_index);
    return cuda_to_status(error);
}

inline KestrelStatus ensure_workspace_locked(KestrelStream* stream,
                                            size_t bytes,
                                            void** out_ptr) {
    if (out_ptr == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_ptr = nullptr;
    if (bytes == 0) {
        return KESTREL_OK;
    }
    if (stream->workspace_bytes >= bytes && stream->workspace != nullptr) {
        *out_ptr = stream->workspace;
        return KESTREL_OK;
    }
    if (is_stream_capturing(stream)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    KestrelStatus status = activate_context(stream->context);
    if (status != KESTREL_OK) {
        return status;
    }
    cudaError_t error = cudaStreamSynchronize(stream->cuda_stream);
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    if (stream->workspace != nullptr) {
        cudaFree(stream->workspace);
        stream->workspace = nullptr;
        stream->workspace_bytes = 0;
    }
    void* fresh = nullptr;
    error = cudaMalloc(&fresh, bytes);
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    stream->workspace = fresh;
    stream->workspace_bytes = bytes;
    *out_ptr = fresh;
    return KESTREL_OK;
}

/* Enqueues a host-to-device copy on stream without waiting for completion.
 * The caller must guarantee host_src stays valid until the copy finishes
 * (synchronize before returning, or keep it alive past the next sync). */
inline KestrelStatus upload_async(KestrelStream* stream,
                                 void* device_dst,
                                 const void* host_src,
                                 size_t bytes) {
    if (bytes == 0) {
        return KESTREL_OK;
    }
    if (is_stream_capturing(stream)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    KestrelStatus status = activate_context(stream->context);
    if (status != KESTREL_OK) {
        return status;
    }
    cudaError_t error = cudaMemcpyAsync(device_dst, host_src, bytes,
                                        cudaMemcpyHostToDevice,
                                        stream->cuda_stream);
    return cuda_to_status(error);
}

/* Copies synchronous host buffers into device memory and waits once. The
 * stream synchronization is required because callers may release or reuse
 * host_src immediately after returning, and cudaMemcpyAsync from pageable or
 * pinned host memory may not have consumed the source yet. */
inline KestrelStatus upload_sync(KestrelStream* stream,
                                void* device_dst,
                                const void* host_src,
                                size_t bytes) {
    if (bytes == 0) {
        return KESTREL_OK;
    }
    KestrelStatus status = upload_async(stream, device_dst, host_src, bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    cudaError_t error = cudaStreamSynchronize(stream->cuda_stream);
    return cuda_to_status(error);
}

inline KestrelStatus download_async(KestrelStream* stream,
                                   void* host_dst,
                                   const void* device_src,
                                   size_t bytes) {
    if (bytes == 0) {
        return KESTREL_OK;
    }
    if (is_stream_capturing(stream)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    KestrelStatus status = activate_context(stream->context);
    if (status != KESTREL_OK) {
        return status;
    }
    cudaError_t error = cudaMemcpyAsync(host_dst, device_src, bytes,
                                        cudaMemcpyDeviceToHost,
                                        stream->cuda_stream);
    return cuda_to_status(error);
}

inline KestrelStatus stream_synchronize(KestrelStream* stream) {
    if (is_stream_capturing(stream)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    KestrelStatus status = activate_context(stream->context);
    if (status != KESTREL_OK) {
        return status;
    }
    return cuda_to_status(cudaStreamSynchronize(stream->cuda_stream));
}

inline KestrelStatus download_sync(KestrelStream* stream,
                                  void* host_dst,
                                  const void* device_src,
                                  size_t bytes) {
    if (bytes == 0) {
        return KESTREL_OK;
    }
    KestrelStatus status = download_async(stream, host_dst, device_src, bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    return stream_synchronize(stream);
}

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_TYPES_H */
