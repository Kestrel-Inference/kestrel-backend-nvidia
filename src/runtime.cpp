#include "api_functions.h"

#include "kernels.h"
#include "native_quant.h"
#include "validation.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace kestrel_nvidia {

namespace {

std::atomic<uint64_t> g_event_sequence{0};

template <typename T>
KestrelStatus copy_out_struct(T* out, const T& value) {
    const uint32_t capacity = out->struct_size;
    const size_t own = sizeof(T);
    if (capacity < own) {
        return KESTREL_ERR_INVALID_ARG;
    }
    std::memcpy(out, &value, own);
    out->struct_size = static_cast<uint32_t>(own);
    return KESTREL_OK;
}

KestrelStatus checked_range(uint64_t buffer_bytes,
                           uint64_t offset,
                           uint64_t bytes,
                           size_t* out_offset,
                           size_t* out_bytes) {
    if (bytes > std::numeric_limits<uint64_t>::max() - offset) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t end = offset + bytes;
    if (end > buffer_bytes) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_offset = static_cast<size_t>(offset);
    *out_bytes = static_cast<size_t>(bytes);
    return KESTREL_OK;
}

struct ResolvedSource {
    const void* host_data = nullptr;
    const uint8_t* device_data = nullptr;
    bool is_device = false;
    uint64_t bytes = 0;
};

KestrelStatus resolve_source(const KestrelContext* context,
                            const KestrelDataSource& source,
                            uint64_t expected_bytes,
                            ResolvedSource* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (source.struct_size < sizeof(KestrelDataSource)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (source.kind == KESTREL_SOURCE_NONE) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (source.kind == KESTREL_SOURCE_HOST) {
        if (expected_bytes > 0 && source.host_data == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (source.host_bytes != expected_bytes) {
            return KESTREL_ERR_INVALID_ARG;
        }
        out->host_data = source.host_data;
        out->device_data = nullptr;
        out->is_device = false;
        out->bytes = expected_bytes;
        return KESTREL_OK;
    }
    if (source.kind == KESTREL_SOURCE_DEVICE) {
        if (source.buffer == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelStatus status = validate_context_buffer(context, source.buffer);
        if (status != KESTREL_OK) {
            return status;
        }
        if (source.byte_length != expected_bytes) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (source.byte_offset >
            std::numeric_limits<uint64_t>::max() - source.byte_length) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t end = source.byte_offset + source.byte_length;
        if (end > source.buffer->bytes) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (source.byte_offset >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return KESTREL_ERR_INVALID_ARG;
        }
        out->host_data = nullptr;
        out->device_data =
            static_cast<const uint8_t*>(source.buffer->device_ptr) +
            static_cast<size_t>(source.byte_offset);
        out->is_device = true;
        out->bytes = expected_bytes;
        return KESTREL_OK;
    }
    return KESTREL_ERR_UNSUPPORTED;
}

struct PinnedStageBuffer {
    void* host = nullptr;
    size_t capacity = 0;
    cudaEvent_t event = nullptr;
    /* 0 = free, 1 = reserved by a caller, 2 = DMA in flight on an event. */
    int state = 0;
};

std::mutex g_pinned_stage_mutex;
std::vector<PinnedStageBuffer*> g_pinned_stages;
size_t g_pinned_stage_bytes = 0;
constexpr size_t kPinnedStageLimitBytes = 256ull * 1024 * 1024;
constexpr size_t kPinnedStageMinBytes = 64ull * 1024;

}  // namespace

bool pinned_stage_acquire(size_t bytes, void** out_host, void** out_token) {
    if (bytes == 0 || out_host == nullptr || out_token == nullptr) {
        return false;
    }
    *out_host = nullptr;
    *out_token = nullptr;
    std::lock_guard<std::mutex> lock(g_pinned_stage_mutex);
    for (PinnedStageBuffer* buffer : g_pinned_stages) {
        if (buffer->state == 2) {
            cudaError_t query = cudaEventQuery(buffer->event);
            if (query == cudaSuccess) {
                buffer->state = 0;
            } else if (query != cudaErrorNotReady) {
                (void)cudaGetLastError();
                buffer->state = 0;
            }
        }
    }
    for (PinnedStageBuffer* buffer : g_pinned_stages) {
        if (buffer->state == 0 && buffer->capacity >= bytes) {
            buffer->state = 1;
            *out_host = buffer->host;
            *out_token = buffer;
            return true;
        }
    }
    if (bytes > kPinnedStageLimitBytes ||
        g_pinned_stage_bytes > kPinnedStageLimitBytes - bytes) {
        return false;
    }
    size_t alloc_bytes = bytes < kPinnedStageMinBytes ? kPinnedStageMinBytes : bytes;
    if (alloc_bytes > kPinnedStageLimitBytes ||
        alloc_bytes > kPinnedStageLimitBytes - g_pinned_stage_bytes) {
        alloc_bytes = bytes;
    }
    void* host = nullptr;
    cudaError_t error =
        cudaHostAlloc(&host, alloc_bytes, cudaHostAllocDefault);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    cudaEvent_t event = nullptr;
    error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFreeHost(host);
        return false;
    }
    auto* buffer = new (std::nothrow) PinnedStageBuffer();
    if (buffer == nullptr) {
        (void)cudaEventDestroy(event);
        (void)cudaFreeHost(host);
        return false;
    }
    buffer->host = host;
    buffer->capacity = alloc_bytes;
    buffer->event = event;
    buffer->state = 1;
    g_pinned_stages.push_back(buffer);
    g_pinned_stage_bytes += alloc_bytes;
    *out_host = host;
    *out_token = buffer;
    return true;
}

KestrelStatus pinned_stage_commit(void* token, cudaStream_t stream) {
    if (token == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    auto* buffer = static_cast<PinnedStageBuffer*>(token);
    std::lock_guard<std::mutex> lock(g_pinned_stage_mutex);
    cudaError_t error = cudaEventRecord(buffer->event, stream);
    if (error != cudaSuccess) {
        buffer->state = 0;
        return cuda_to_status(error);
    }
    buffer->state = 2;
    return KESTREL_OK;
}

void pinned_stage_abort(void* token) {
    if (token == nullptr) {
        return;
    }
    auto* buffer = static_cast<PinnedStageBuffer*>(token);
    std::lock_guard<std::mutex> lock(g_pinned_stage_mutex);
    buffer->state = 0;
}

void pinned_stage_release_all() {
    std::lock_guard<std::mutex> lock(g_pinned_stage_mutex);
    for (PinnedStageBuffer* buffer : g_pinned_stages) {
        if (buffer->event != nullptr) {
            (void)cudaEventDestroy(buffer->event);
        }
        if (buffer->host != nullptr) {
            (void)cudaFreeHost(buffer->host);
        }
        delete buffer;
    }
    g_pinned_stages.clear();
    g_pinned_stage_bytes = 0;
}

KestrelStatus api_plugin_release(KestrelPlugin* plugin) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_plugin(plugin);
        if (status != KESTREL_OK) {
            return status;
        }
        pinned_stage_release_all();
        plugin->magic = 0;
        delete plugin;
        return KESTREL_OK;
    });
}

KestrelStatus api_plugin_device_count(KestrelPlugin* plugin, uint32_t* out_count) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_plugin(plugin);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out_count == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        *out_count = plugin->device_count;
        return KESTREL_OK;
    });
}

KestrelStatus api_plugin_device_caps(KestrelPlugin* plugin,
                                    uint32_t device_index,
                                    KestrelDeviceCaps* out) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_plugin(plugin);
        if (status != KESTREL_OK) {
            return status;
        }
        if (device_index >= plugin->device_count) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out->struct_size < sizeof(KestrelDeviceCaps)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        cudaError_t error = cudaSetDevice(static_cast<int>(device_index));
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        cudaDeviceProp prop{};
        error = cudaGetDeviceProperties(&prop, static_cast<int>(device_index));
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        error = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        KestrelDeviceCaps caps{};
        caps.struct_size = static_cast<uint32_t>(sizeof(KestrelDeviceCaps));
        caps.caps_version = KESTREL_DEVICE_CAPS_VERSION;
        auto write_fixed = [](char* dst, size_t dst_len, const char* src) {
            if (dst_len == 0) {
                return;
            }
            std::strncpy(dst, src, dst_len - 1);
            dst[dst_len - 1] = '\0';
        };
        write_fixed(caps.vendor, sizeof(caps.vendor), kPluginVendor);
        write_fixed(caps.device_name, sizeof(caps.device_name), prop.name);
        char arch[32];
        std::snprintf(arch, sizeof(arch), "sm_%u%u",
                      static_cast<unsigned>(prop.major),
                      static_cast<unsigned>(prop.minor));
        write_fixed(caps.arch, sizeof(caps.arch), arch);
        caps.compute_major = static_cast<uint32_t>(prop.major);
        caps.compute_minor = static_cast<uint32_t>(prop.minor);
        caps.vram_total_bytes = static_cast<uint64_t>(total_bytes);
        caps.vram_free_bytes = static_cast<uint64_t>(free_bytes);
        /* Derive bandwidth from the queried device attributes instead of a fixed
         * card assumption; report 0 (unknown) when unavailable. */
        uint64_t bandwidth_bytes_per_sec = 0;
        int memory_clock_khz = 0;
        int memory_bus_width = 0;
        if (cudaDeviceGetAttribute(&memory_clock_khz,
                                   cudaDevAttrMemoryClockRate,
                                   static_cast<int>(device_index)) ==
                cudaSuccess &&
            cudaDeviceGetAttribute(&memory_bus_width,
                                   cudaDevAttrGlobalMemoryBusWidth,
                                   static_cast<int>(device_index)) ==
                cudaSuccess &&
            memory_clock_khz > 0 && memory_bus_width > 0) {
            bandwidth_bytes_per_sec =
                static_cast<uint64_t>(memory_clock_khz) * 1000ull * 2ull *
                static_cast<uint64_t>(memory_bus_width) / 8ull;
        }
        caps.memory_bandwidth_bytes_per_sec = bandwidth_bytes_per_sec;
        caps.compute_units = static_cast<uint32_t>(prop.multiProcessorCount);
        caps.max_shared_mem_per_block =
            static_cast<uint32_t>(prop.sharedMemPerBlock);
        caps.warp_size = static_cast<uint32_t>(prop.warpSize);
        caps.concurrency_flags = KESTREL_CONCURRENCY_CONTEXT_THREAD_SAFE;
        caps.dtype_mask = KESTREL_DTYPE_BIT(KESTREL_DTYPE_F32) |
                          KESTREL_DTYPE_BIT(KESTREL_DTYPE_F16) |
                          KESTREL_DTYPE_BIT(KESTREL_DTYPE_BF16);
        caps.quant_mask = KESTREL_QUANT_BIT(KESTREL_QUANT_NONE) |
                          KESTREL_QUANT_BIT(KESTREL_QUANT_BLOCK_SCALED) |
                          KESTREL_QUANT_BIT(KESTREL_QUANT_PER_CHANNEL) |
                          KESTREL_QUANT_BIT(KESTREL_QUANT_NVFP4) |
                          kNativeQuantMask;
        caps.feature_mask = kPluginFeatureMask;
        caps.max_concurrency_hint = 8;
        caps.reserved0 = 0;
        return copy_out_struct(out, caps);
    });
}

KestrelStatus api_context_create(KestrelPlugin* plugin,
                                uint32_t device_index,
                                KestrelContext** out) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_plugin(plugin);
        if (status != KESTREL_OK) {
            return status;
        }
        if (device_index >= plugin->device_count) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        cudaError_t error = cudaSetDevice(static_cast<int>(device_index));
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        KestrelContext* context = new KestrelContext();
        context->magic = kMagicContext;
        context->device_index = static_cast<int>(device_index);
        *out = context;
        return KESTREL_OK;
    });
}

KestrelStatus api_context_destroy(KestrelContext* context) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        context->magic = 0;
        delete context;
        return KESTREL_OK;
    });
}

KestrelStatus api_buffer_alloc(KestrelContext* context,
                              uint64_t bytes,
                              KestrelBuffer** out) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        const size_t alloc_bytes =
            bytes == 0 ? 1 : static_cast<size_t>(bytes);
        void* pointer = nullptr;
        cudaError_t error = cudaMalloc(&pointer, alloc_bytes);
        if (error != cudaSuccess) {
            if (error == cudaErrorInvalidValue) {
                cudaGetLastError();
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            return cuda_to_status(error);
        }
        if (bytes > 0) {
            error = cudaMemsetAsync(pointer, 0, static_cast<size_t>(bytes),
                                    nullptr);
            if (error == cudaSuccess) {
                /* The buffer is normally consumed on an arbitrary nonblocking
                 * stream, so its zero initialization must complete first. */
                error = cudaStreamSynchronize(nullptr);
            }
            if (error != cudaSuccess) {
                cudaFree(pointer);
                return cuda_to_status(error);
            }
        }
        KestrelBuffer* buffer = new KestrelBuffer();
        buffer->magic = kMagicBuffer;
        buffer->context = context;
        buffer->device_ptr = pointer;
        buffer->bytes = bytes;
        *out = buffer;
        return KESTREL_OK;
    });
}

KestrelStatus api_buffer_free(KestrelBuffer* buffer) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(buffer, kMagicBuffer)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelContext* context = buffer->context;
        if (context != nullptr) {
            cudaSetDevice(context->device_index);
        }
        cudaError_t error =
            buffer->device_ptr != nullptr ? cudaFree(buffer->device_ptr)
                                          : cudaSuccess;
        buffer->magic = 0;
        buffer->device_ptr = nullptr;
        delete buffer;
        return cuda_to_status(error);
    });
}

KestrelStatus api_pinned_host_alloc(KestrelContext* context,
                                   uint64_t bytes,
                                   KestrelHostBuffer** out,
                                   void** out_ptr) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out == nullptr || out_ptr == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        const size_t alloc_bytes =
            bytes == 0 ? 1 : static_cast<size_t>(bytes);
        void* pointer = nullptr;
        cudaError_t error = cudaHostAlloc(&pointer, alloc_bytes, cudaHostAllocDefault);
        if (error != cudaSuccess) {
            if (error == cudaErrorInvalidValue) {
                cudaGetLastError();
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            return cuda_to_status(error);
        }
        if (bytes > 0) {
            std::memset(pointer, 0, static_cast<size_t>(bytes));
        }
        KestrelHostBuffer* buffer = new KestrelHostBuffer();
        buffer->magic = kMagicHostBuffer;
        buffer->context = context;
        buffer->host_ptr = pointer;
        buffer->bytes = bytes;
        *out = buffer;
        *out_ptr = pointer;
        return KESTREL_OK;
    });
}

KestrelStatus api_pinned_host_free(KestrelHostBuffer* buffer) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(buffer, kMagicHostBuffer)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelContext* context = buffer->context;
        if (context != nullptr) {
            cudaSetDevice(context->device_index);
        }
        cudaError_t error =
            buffer->host_ptr != nullptr ? cudaFreeHost(buffer->host_ptr)
                                        : cudaSuccess;
        buffer->magic = 0;
        buffer->host_ptr = nullptr;
        delete buffer;
        return cuda_to_status(error);
    });
}

KestrelStatus api_stream_create(KestrelContext* context, KestrelStream** out) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        cudaStream_t stream = nullptr;
        cudaError_t error =
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        KestrelStream* handle = new KestrelStream();
        handle->magic = kMagicStream;
        handle->context = context;
        handle->cuda_stream = stream;
        handle->workspace = nullptr;
        handle->workspace_bytes = 0;
        handle->capturing.store(false, std::memory_order_release);
        *out = handle;
        return KESTREL_OK;
    });
}

KestrelStatus api_stream_destroy(KestrelStream* stream) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(stream, kMagicStream)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelStatus status = KESTREL_OK;
        {
            std::lock_guard<std::mutex> lock(stream->mutex);
            if (stream->context != nullptr) {
                cudaSetDevice(stream->context->device_index);
            }
            if (stream->capturing.load(std::memory_order_acquire) &&
                stream->cuda_stream != nullptr) {
                cudaGraph_t stale = nullptr;
                (void)cudaStreamEndCapture(stream->cuda_stream, &stale);
                if (stale != nullptr) {
                    (void)cudaGraphDestroy(stale);
                }
                (void)cudaGetLastError();
                stream->capturing.store(false, std::memory_order_release);
            }
            cudaError_t error =
                stream->cuda_stream != nullptr
                    ? cudaStreamSynchronize(stream->cuda_stream)
                    : cudaSuccess;
            status = cuda_to_status(error);
            if (stream->workspace != nullptr) {
                cudaFree(stream->workspace);
                stream->workspace = nullptr;
                stream->workspace_bytes = 0;
            }
            for (KestrelMoeTableCacheEntry& entry : stream->moe_tables) {
                if (entry.gate_device != nullptr) {
                    (void)cudaFree(entry.gate_device);
                    entry.gate_device = nullptr;
                }
                if (entry.down_device != nullptr) {
                    (void)cudaFree(entry.down_device);
                    entry.down_device = nullptr;
                }
            }
            stream->moe_tables.clear();
            for (KestrelMistral5MoeTableCacheEntry& entry :
                 stream->mistral5_moe_tables) {
                if (entry.device != nullptr) {
                    (void)cudaFree(entry.device);
                    entry.device = nullptr;
                }
            }
            stream->mistral5_moe_tables.clear();
            if (stream->cuda_stream != nullptr) {
                error = cudaStreamDestroy(stream->cuda_stream);
                if (status == KESTREL_OK) {
                    status = cuda_to_status(error);
                }
                stream->cuda_stream = nullptr;
            }
            stream->magic = 0;
        }
        delete stream;
        return status;
    });
}


namespace {

/* Low-latency completion wait for tiny pinned D2H route readbacks. Blocking
 * cudaStreamSynchronize can sleep/yield for hundreds of microseconds on tiny
 * transfers; active polling keeps host wake-up latency to a few us. */
cudaError_t spin_wait_stream(cudaStream_t stream) {
    unsigned spins = 0;
    for (;;) {
        cudaError_t error = cudaStreamQuery(stream);
        if (error == cudaSuccess) {
            return cudaSuccess;
        }
        if (error != cudaErrorNotReady) {
            return error;
        }
        ++spins;
        if ((spins & 0xFFu) == 0u) {
            std::this_thread::yield();
        }
    }
}

}  // namespace

KestrelStatus api_stream_sync(KestrelStream* stream) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(stream, kMagicStream)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelStatus status = activate_context(stream->context);
        if (status != KESTREL_OK) {
            return status;
        }
        cudaError_t error = cudaStreamSynchronize(stream->cuda_stream);
        return cuda_to_status(error);
    });
}

KestrelStatus api_event_create(KestrelContext* context, KestrelEvent** out) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        cudaEvent_t event = nullptr;
        cudaError_t error = cudaEventCreate(&event);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        KestrelEvent* handle = new KestrelEvent();
        handle->magic = kMagicEvent;
        handle->context = context;
        handle->cuda_event = event;
        handle->recorded = false;
        *out = handle;
        return KESTREL_OK;
    });
}

KestrelStatus api_event_destroy(KestrelEvent* event) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(event, kMagicEvent)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (event->context != nullptr) {
            cudaSetDevice(event->context->device_index);
        }
        cudaError_t error =
            event->cuda_event != nullptr ? cudaEventDestroy(event->cuda_event)
                                         : cudaSuccess;
        event->magic = 0;
        event->cuda_event = nullptr;
        delete event;
        return cuda_to_status(error);
    });
}

KestrelStatus api_event_record(KestrelEvent* event, KestrelStream* stream) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(event, kMagicEvent) ||
            !validate_magic(stream, kMagicStream)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (event->context != stream->context) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelStatus status = activate_context(event->context);
        if (status != KESTREL_OK) {
            return status;
        }
        cudaError_t error =
            cudaEventRecord(event->cuda_event, stream->cuda_stream);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        event->recorded = true;
        event->record_seq =
            g_event_sequence.fetch_add(1, std::memory_order_relaxed) + 1;
        return KESTREL_OK;
    });
}

KestrelStatus api_stream_wait_event(KestrelStream* stream, KestrelEvent* event) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(stream, kMagicStream) ||
            !validate_magic(event, kMagicEvent)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (stream->context != event->context || !event->recorded) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelStatus status = activate_context(stream->context);
        if (status != KESTREL_OK) {
            return status;
        }
        cudaError_t error =
            cudaStreamWaitEvent(stream->cuda_stream, event->cuda_event, 0);
        return cuda_to_status(error);
    });
}

KestrelStatus api_event_elapsed_ns(KestrelEvent* start,
                                  KestrelEvent* end,
                                  uint64_t* out_ns) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(start, kMagicEvent) ||
            !validate_magic(end, kMagicEvent)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out_ns == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (start->context != end->context || !start->recorded ||
            !end->recorded) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (start == end) {
            *out_ns = 0;
            return KESTREL_OK;
        }
        if (start->record_seq > end->record_seq) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelStatus status = activate_context(start->context);
        if (status != KESTREL_OK) {
            return status;
        }
        float elapsed_ms = 0.0f;
        cudaError_t error =
            cudaEventElapsedTime(&elapsed_ms, start->cuda_event, end->cuda_event);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        if (!(elapsed_ms >= 0.0f) || !std::isfinite(elapsed_ms)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        *out_ns = static_cast<uint64_t>(
            static_cast<double>(elapsed_ms) * 1000000.0 + 0.5);
        return KESTREL_OK;
    });
}

KestrelStatus api_copy_h2d(KestrelStream* stream,
                          const void* src,
                          KestrelBuffer* dst,
                          uint64_t dst_offset,
                          uint64_t bytes) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(stream, kMagicStream) ||
            !validate_magic(dst, kMagicBuffer)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (stream->context != dst->context) {
            return KESTREL_ERR_INVALID_ARG;
        }
        stream->api_seq.fetch_add(1, std::memory_order_relaxed);
        if (bytes > 0 && src == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        size_t offset = 0;
        size_t count = 0;
        KestrelStatus status =
            checked_range(dst->bytes, dst_offset, bytes, &offset, &count);
        if (status != KESTREL_OK) {
            return status;
        }
        if (count == 0) {
            return KESTREL_OK;
        }
        if (is_stream_capturing(stream)) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        status = activate_context(stream->context);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* target = static_cast<uint8_t*>(dst->device_ptr) + offset;
        cudaPointerAttributes attrs{};
        cudaError_t attr_error = cudaPointerGetAttributes(&attrs, src);
        if (attr_error != cudaSuccess) {
            (void)cudaGetLastError();
        }
        const bool pinned_host =
            attr_error == cudaSuccess && attrs.type == cudaMemoryTypeHost;
        if (pinned_host) {
            void* staged = nullptr;
            void* token = nullptr;
            if (pinned_stage_acquire(count, &staged, &token)) {
                std::memcpy(staged, src, count);
                cudaError_t error = cudaMemcpyAsync(
                    target, staged, count, cudaMemcpyHostToDevice,
                    stream->cuda_stream);
                if (error != cudaSuccess) {
                    (void)cudaStreamSynchronize(stream->cuda_stream);
                    pinned_stage_abort(token);
                    return cuda_to_status(error);
                }
                return pinned_stage_commit(token, stream->cuda_stream);
            }
        }
        /* Pageable host memory is staged into driver/internal pinned memory
         * before cudaMemcpyAsync returns, so the source is safe to release and
         * consumers on this stream are ordered after the copy. */
        cudaError_t error = cudaMemcpyAsync(target, src, count,
                                            cudaMemcpyHostToDevice,
                                            stream->cuda_stream);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        if (attr_error != cudaSuccess || attrs.type != cudaMemoryTypeUnregistered) {
            error = cudaStreamSynchronize(stream->cuda_stream);
        }
        return cuda_to_status(error);
    });
}

KestrelStatus api_copy_d2h(KestrelStream* stream,
                          KestrelBuffer* src,
                          uint64_t src_offset,
                          void* dst,
                          uint64_t bytes) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(stream, kMagicStream) ||
            !validate_magic(src, kMagicBuffer)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (stream->context != src->context) {
            return KESTREL_ERR_INVALID_ARG;
        }
        stream->api_seq.fetch_add(1, std::memory_order_relaxed);
        if (bytes > 0 && dst == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        size_t offset = 0;
        size_t count = 0;
        KestrelStatus status =
            checked_range(src->bytes, src_offset, bytes, &offset, &count);
        if (status != KESTREL_OK) {
            return status;
        }
        if (count == 0) {
            return KESTREL_OK;
        }
        if (is_stream_capturing(stream)) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        status = activate_context(stream->context);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* source = static_cast<uint8_t*>(src->device_ptr) + offset;
        cudaPointerAttributes attrs{};
        cudaError_t attr_error = cudaPointerGetAttributes(&attrs, dst);
        if (attr_error != cudaSuccess) {
            (void)cudaGetLastError();
        }
        const bool pinned_dst =
            attr_error == cudaSuccess && attrs.type == cudaMemoryTypeHost;
        cudaError_t error = cudaMemcpyAsync(dst, source, count,
                                            cudaMemcpyDeviceToHost,
                                            stream->cuda_stream);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        /* Callers may consume the host destination immediately after return.
         * Pinned destinations are tiny decode route readbacks: spin-poll so
         * host wake-up latency stays low instead of sleeping in the driver. */
        error = pinned_dst ? spin_wait_stream(stream->cuda_stream)
                           : cudaStreamSynchronize(stream->cuda_stream);
        return cuda_to_status(error);
    });
}

KestrelStatus api_copy_d2d(KestrelStream* stream,
                          KestrelBuffer* dst,
                          uint64_t dst_offset,
                          KestrelBuffer* src,
                          uint64_t src_offset,
                          uint64_t bytes) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(stream, kMagicStream) ||
            !validate_magic(dst, kMagicBuffer) ||
            !validate_magic(src, kMagicBuffer)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (stream->context != dst->context || stream->context != src->context) {
            return KESTREL_ERR_INVALID_ARG;
        }
        stream->api_seq.fetch_add(1, std::memory_order_relaxed);
        size_t doff = 0;
        size_t dcount = 0;
        size_t soff = 0;
        size_t scount = 0;
        KestrelStatus status =
            checked_range(dst->bytes, dst_offset, bytes, &doff, &dcount);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_range(src->bytes, src_offset, bytes, &soff, &scount);
        if (status != KESTREL_OK) {
            return status;
        }
        if (dcount != scount) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (dcount == 0) {
            return KESTREL_OK;
        }
        status = activate_context(stream->context);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* dst_ptr = static_cast<uint8_t*>(dst->device_ptr) + doff;
        auto* src_ptr = static_cast<uint8_t*>(src->device_ptr) + soff;
        const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_ptr);
        const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src_ptr);
        const bool overlaps_ranges =
            (dst_addr < src_addr + dcount && src_addr < dst_addr + dcount);
        cudaError_t error = cudaSuccess;
        if (!overlaps_ranges) {
            error = cudaMemcpyAsync(dst_ptr, src_ptr, dcount,
                                    cudaMemcpyDeviceToDevice,
                                    stream->cuda_stream);
            return cuda_to_status(error);
        }
        std::lock_guard<std::mutex> lock(stream->mutex);
        void* temp = nullptr;
        status = ensure_workspace_locked(stream, dcount, &temp);
        if (status != KESTREL_OK) {
            return status;
        }
        error = cudaMemcpyAsync(temp, src_ptr, dcount, cudaMemcpyDeviceToDevice,
                                stream->cuda_stream);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        error = cudaMemcpyAsync(dst_ptr, temp, dcount, cudaMemcpyDeviceToDevice,
                                stream->cuda_stream);
        return cuda_to_status(error);
    });
}

KestrelStatus api_memset_bytes(KestrelStream* stream,
                              KestrelBuffer* dst,
                              uint64_t dst_offset,
                              uint32_t value,
                              uint64_t bytes) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(stream, kMagicStream) ||
            !validate_magic(dst, kMagicBuffer)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (stream->context != dst->context) {
            return KESTREL_ERR_INVALID_ARG;
        }
        stream->api_seq.fetch_add(1, std::memory_order_relaxed);
        size_t offset = 0;
        size_t count = 0;
        KestrelStatus status =
            checked_range(dst->bytes, dst_offset, bytes, &offset, &count);
        if (status != KESTREL_OK) {
            return status;
        }
        if (count == 0) {
            return KESTREL_OK;
        }
        status = activate_context(stream->context);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* target = static_cast<uint8_t*>(dst->device_ptr) + offset;
        cudaError_t error = cudaMemsetAsync(
            target, static_cast<unsigned char>(value & 0xFFu), count,
            stream->cuda_stream);
        return cuda_to_status(error);
    });
}

KestrelStatus api_prepare_weight(KestrelContext* context,
                                const KestrelWeightView* weight,
                                KestrelPreparedWeight** out) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        if (weight == nullptr || out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (weight->struct_size < sizeof(KestrelWeightView)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (weight->quant.struct_size < sizeof(KestrelQuantSchema)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint32_t quant_kind = weight->quant.kind;
        if (quant_kind == KESTREL_QUANT_NONE) {
            if (weight->flags != 0) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            const uint64_t element_size = dtype_size_or_zero(weight->dtype);
            if (element_size == 0 || !is_float_dtype(weight->dtype)) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            if (weight->rank != 2) {
                return KESTREL_ERR_INVALID_ARG;
            }
            const uint64_t rows = weight->shape[0];
            const uint64_t cols = weight->shape[1];
            if (weight->strides[0] != cols || weight->strides[1] != 1) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            uint64_t numel = 0;
            status = checked_mul_u64(rows, cols, &numel);
            if (status != KESTREL_OK) {
                return status;
            }
            uint64_t byte_len = 0;
            status = checked_mul_u64(numel, element_size, &byte_len);
            if (status != KESTREL_OK) {
                return status;
            }
            ResolvedSource source;
            status = resolve_source(context, weight->data, byte_len, &source);
            if (status != KESTREL_OK) {
                return status;
            }
            if (weight->scales.kind != KESTREL_SOURCE_NONE ||
                weight->zero_points.kind != KESTREL_SOURCE_NONE) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            if (numel > std::numeric_limits<size_t>::max() / sizeof(float)) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            status = activate_context(context);
            if (status != KESTREL_OK) {
                return status;
            }
            const size_t float_count =
                numel == 0 ? 1 : static_cast<size_t>(numel);
            float* values = nullptr;
            cudaError_t error =
                cudaMalloc(reinterpret_cast<void**>(&values),
                           float_count * sizeof(float));
            if (error != cudaSuccess) {
                return cuda_to_status(error);
            }
            if (numel > 0) {
                if (!source.is_device) {
                    if (byte_len > static_cast<uint64_t>(
                                       std::numeric_limits<size_t>::max())) {
                        cudaFree(values);
                        return KESTREL_ERR_OUT_OF_MEMORY;
                    }
                    void* temp = nullptr;
                    error = cudaMalloc(&temp, static_cast<size_t>(byte_len));
                    if (error != cudaSuccess) {
                        cudaFree(values);
                        return cuda_to_status(error);
                    }
                    error = cudaMemcpy(temp, source.host_data,
                                       static_cast<size_t>(byte_len),
                                       cudaMemcpyHostToDevice);
                    if (error == cudaSuccess) {
                        status = launch_convert_to_f32(
                            temp, weight->dtype, values, numel, nullptr);
                        if (status == KESTREL_OK) {
                            error = cudaStreamSynchronize(nullptr);
                            status = cuda_to_status(error);
                        }
                    } else {
                        status = cuda_to_status(error);
                    }
                    cudaFree(temp);
                    if (status != KESTREL_OK) {
                        cudaFree(values);
                        return status;
                    }
                } else {
                    status = launch_convert_to_f32(source.device_data,
                                                   weight->dtype, values,
                                                   numel, nullptr);
                    if (status == KESTREL_OK) {
                        error = cudaStreamSynchronize(nullptr);
                        status = cuda_to_status(error);
                    }
                    if (status != KESTREL_OK) {
                        cudaFree(values);
                        return status;
                    }
                }
            }
            KestrelPreparedWeight* prepared = new KestrelPreparedWeight();
            prepared->magic = kMagicWeight;
            prepared->context = context;
            prepared->dtype = weight->dtype;
            prepared->kind = KESTREL_QUANT_NONE;
            prepared->group_size = 0;
            prepared->rows = rows;
            prepared->cols = cols;
            prepared->values = values;
            *out = prepared;
            return KESTREL_OK;
        }
        if (quant_kind == KESTREL_QUANT_NVFP4) {
            if (weight->flags != 0 ||
                weight->quant.storage_dtype != KESTREL_DTYPE_UINT8 ||
                weight->quant.scale_dtype != KESTREL_DTYPE_UINT8 ||
                weight->quant.zero_point_dtype != KESTREL_DTYPE_UNKNOWN ||
                weight->quant.group_size != 16 ||
                weight->quant.flags != 0 ||
                weight->quant.reserved0 != 0 ||
                weight->dtype != KESTREL_DTYPE_UINT8) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            if (weight->zero_points.kind != KESTREL_SOURCE_NONE) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            if (weight->rank != 2) {
                return KESTREL_ERR_INVALID_ARG;
            }
            const uint64_t rows = weight->shape[0];
            const uint64_t cols = weight->shape[1];
            if (rows == 0 || cols == 0 || (cols % 16u) != 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
            if (weight->strides[0] != cols || weight->strides[1] != 1) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            uint64_t data_bytes = 0;
            uint64_t scale_e4m3_bytes = 0;
            status = nvfp4_quant_matrix_bytes(rows, cols, &data_bytes,
                                              &scale_e4m3_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
            if (data_bytes == 0 || scale_e4m3_bytes == 0 ||
                data_bytes >
                    static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
                scale_e4m3_bytes >
                    static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            uint64_t host_scale_bytes = 0;
            status = nvfp4_host_scales_bytes(rows, cols, &host_scale_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
            ResolvedSource data_source;
            status = resolve_source(context, weight->data, data_bytes,
                                    &data_source);
            if (status != KESTREL_OK) {
                return status;
            }
            ResolvedSource scales_source;
            status = resolve_source(context, weight->scales, host_scale_bytes,
                                    &scales_source);
            if (status != KESTREL_OK) {
                return status;
            }
            status = activate_context(context);
            if (status != KESTREL_OK) {
                return status;
            }
            float global_scale = 0.0f;
            const size_t tail_off = static_cast<size_t>(scale_e4m3_bytes);
            if (!scales_source.is_device) {
                const auto* tail =
                    static_cast<const uint8_t*>(scales_source.host_data) +
                    tail_off;
                const uint32_t bits =
                    static_cast<uint32_t>(tail[0]) |
                    (static_cast<uint32_t>(tail[1]) << 8) |
                    (static_cast<uint32_t>(tail[2]) << 16) |
                    (static_cast<uint32_t>(tail[3]) << 24);
                std::memcpy(&global_scale, &bits, sizeof(global_scale));
            } else {
                uint8_t tail[4] = {0, 0, 0, 0};
                cudaError_t copy_error = cudaMemcpy(
                    tail, scales_source.device_data + tail_off, 4,
                    cudaMemcpyDeviceToHost);
                if (copy_error != cudaSuccess) {
                    return cuda_to_status(copy_error);
                }
                const uint32_t bits =
                    static_cast<uint32_t>(tail[0]) |
                    (static_cast<uint32_t>(tail[1]) << 8) |
                    (static_cast<uint32_t>(tail[2]) << 16) |
                    (static_cast<uint32_t>(tail[3]) << 24);
                std::memcpy(&global_scale, &bits, sizeof(global_scale));
            }
            if (!std::isfinite(global_scale) || global_scale <= 0.0f) {
                return KESTREL_ERR_INVALID_ARG;
            }
            const size_t data_size = static_cast<size_t>(data_bytes);
            const size_t scale_size = static_cast<size_t>(scale_e4m3_bytes);
            void* qdata = nullptr;
            cudaError_t error = cudaMalloc(&qdata, data_size);
            if (error != cudaSuccess) {
                return cuda_to_status(error);
            }
            void* scale_mem = nullptr;
            error = cudaMalloc(&scale_mem, scale_size);
            if (error != cudaSuccess) {
                cudaFree(qdata);
                return cuda_to_status(error);
            }
            auto copy_source = [](void* dst, const ResolvedSource& src,
                                  size_t bytes) {
                const void* from = src.is_device
                                       ? static_cast<const void*>(
                                             src.device_data)
                                       : src.host_data;
                const cudaMemcpyKind kind =
                    src.is_device ? cudaMemcpyDeviceToDevice
                                  : cudaMemcpyHostToDevice;
                return cudaMemcpyAsync(dst, from, bytes, kind, nullptr);
            };
            error = copy_source(qdata, data_source, data_size);
            if (error == cudaSuccess) {
                error = copy_source(scale_mem, scales_source, scale_size);
            }
            if (error == cudaSuccess) {
                error = cudaStreamSynchronize(nullptr);
            }
            if (error != cudaSuccess) {
                cudaFree(qdata);
                cudaFree(scale_mem);
                return cuda_to_status(error);
            }
            KestrelPreparedWeight* prepared = new KestrelPreparedWeight();
            prepared->magic = kMagicWeight;
            prepared->context = context;
            prepared->dtype = weight->dtype;
            prepared->kind = quant_kind;
            prepared->group_size = 16;
            prepared->rows = rows;
            prepared->cols = cols;
            prepared->values = nullptr;
            prepared->qdata = qdata;
            prepared->scales = static_cast<uint16_t*>(scale_mem);
            prepared->global_scale = global_scale;
            *out = prepared;
            return KESTREL_OK;
        }
        uint32_t native_elements = 0;
        if (native_quant_block_info(quant_kind, &native_elements, nullptr)) {
            if (weight->flags != 0 ||
                weight->quant.storage_dtype != KESTREL_DTYPE_UINT8 ||
                weight->quant.scale_dtype != KESTREL_DTYPE_UNKNOWN ||
                weight->quant.zero_point_dtype != KESTREL_DTYPE_UNKNOWN ||
                weight->quant.group_size != native_elements ||
                weight->quant.flags != 0 ||
                weight->quant.reserved0 != 0 ||
                weight->dtype != KESTREL_DTYPE_UINT8) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            if (weight->scales.kind != KESTREL_SOURCE_NONE ||
                weight->zero_points.kind != KESTREL_SOURCE_NONE) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            if (weight->rank != 2) {
                return KESTREL_ERR_INVALID_ARG;
            }
            const uint64_t rows = weight->shape[0];
            const uint64_t cols = weight->shape[1];
            if (rows == 0 || cols == 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
            if (weight->strides[0] != cols || weight->strides[1] != 1) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            uint64_t data_bytes = 0;
            status = native_quant_matrix_bytes(quant_kind, rows, cols,
                                               &data_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
            if (data_bytes == 0 ||
                data_bytes > static_cast<uint64_t>(
                                 std::numeric_limits<size_t>::max())) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            ResolvedSource data_source;
            status =
                resolve_source(context, weight->data, data_bytes, &data_source);
            if (status != KESTREL_OK) {
                return status;
            }
            status = activate_context(context);
            if (status != KESTREL_OK) {
                return status;
            }
            const size_t data_size = static_cast<size_t>(data_bytes);
            void* qdata = nullptr;
            cudaError_t error = cudaMalloc(&qdata, data_size);
            if (error != cudaSuccess) {
                return cuda_to_status(error);
            }
            const void* from = data_source.is_device
                                   ? static_cast<const void*>(
                                         data_source.device_data)
                                   : data_source.host_data;
            const cudaMemcpyKind copy_kind =
                data_source.is_device ? cudaMemcpyDeviceToDevice
                                      : cudaMemcpyHostToDevice;
            error = cudaMemcpyAsync(qdata, from, data_size, copy_kind,
                                    nullptr);
            if (error == cudaSuccess) {
                error = cudaStreamSynchronize(nullptr);
            }
            if (error != cudaSuccess) {
                cudaFree(qdata);
                return cuda_to_status(error);
            }
            KestrelPreparedWeight* prepared = new KestrelPreparedWeight();
            prepared->magic = kMagicWeight;
            prepared->context = context;
            prepared->dtype = weight->dtype;
            prepared->kind = quant_kind;
            prepared->group_size = native_elements;
            prepared->rows = rows;
            prepared->cols = cols;
            prepared->values = nullptr;
            prepared->qdata = qdata;
            prepared->scales = nullptr;
            *out = prepared;
            return KESTREL_OK;
        }
        if (quant_kind != KESTREL_QUANT_BLOCK_SCALED &&
            quant_kind != KESTREL_QUANT_PER_CHANNEL) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (weight->quant.reserved0 != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (weight->flags != 0 || weight->quant.flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (weight->rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t rows = weight->shape[0];
        const uint64_t cols = weight->shape[1];
        if (rows == 0 || cols == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (weight->strides[0] != cols || weight->strides[1] != 1) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const bool block_scaled =
            quant_kind == KESTREL_QUANT_BLOCK_SCALED;
        const uint32_t expected_dtype =
            block_scaled ? KESTREL_DTYPE_INT4 : KESTREL_DTYPE_INT8;
        if (weight->dtype != expected_dtype ||
            weight->quant.storage_dtype != expected_dtype ||
            weight->quant.scale_dtype != KESTREL_DTYPE_F16 ||
            weight->quant.zero_point_dtype != KESTREL_DTYPE_UNKNOWN) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (block_scaled) {
            if (weight->quant.group_size != 32) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            if ((cols % 32) != 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
        } else if (weight->quant.group_size != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (weight->zero_points.kind != KESTREL_SOURCE_NONE) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        uint64_t numel = 0;
        status = checked_mul_u64(rows, cols, &numel);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t data_bytes = 0;
        uint64_t scales_bytes = 0;
        if (block_scaled) {
            if ((numel % 2) != 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
            data_bytes = numel / 2;
            uint64_t groups = cols / 32;
            uint64_t scale_count = 0;
            status = checked_mul_u64(rows, groups, &scale_count);
            if (status != KESTREL_OK) {
                return status;
            }
            status = checked_mul_u64(scale_count, 2, &scales_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
        } else {
            data_bytes = numel;
            status = checked_mul_u64(rows, 2, &scales_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        if (data_bytes == 0 || scales_bytes == 0 ||
            data_bytes >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
            scales_bytes >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        ResolvedSource data_source;
        status = resolve_source(context, weight->data, data_bytes,
                                &data_source);
        if (status != KESTREL_OK) {
            return status;
        }
        ResolvedSource scales_source;
        status = resolve_source(context, weight->scales, scales_bytes,
                                &scales_source);
        if (status != KESTREL_OK) {
            return status;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        const size_t data_size = static_cast<size_t>(data_bytes);
        const size_t scales_size = static_cast<size_t>(scales_bytes);
        void* qdata = nullptr;
        cudaError_t error = cudaMalloc(&qdata, data_size);
        if (error != cudaSuccess) {
            return cuda_to_status(error);
        }
        void* scale_mem = nullptr;
        error = cudaMalloc(&scale_mem, scales_size);
        if (error != cudaSuccess) {
            cudaFree(qdata);
            return cuda_to_status(error);
        }
        auto copy_source = [](void* dst, const ResolvedSource& src) {
            const void* from = src.is_device
                                   ? static_cast<const void*>(src.device_data)
                                   : src.host_data;
            const cudaMemcpyKind kind = src.is_device
                                            ? cudaMemcpyDeviceToDevice
                                            : cudaMemcpyHostToDevice;
            return cudaMemcpyAsync(dst, from,
                                   static_cast<size_t>(src.bytes), kind,
                                   nullptr);
        };
        error = copy_source(qdata, data_source);
        if (error == cudaSuccess) {
            error = copy_source(scale_mem, scales_source);
        }
        if (error == cudaSuccess) {
            error = cudaStreamSynchronize(nullptr);
        }
        if (error != cudaSuccess) {
            cudaFree(qdata);
            cudaFree(scale_mem);
            return cuda_to_status(error);
        }
        KestrelPreparedWeight* prepared = new KestrelPreparedWeight();
        prepared->magic = kMagicWeight;
        prepared->context = context;
        prepared->dtype = weight->dtype;
        prepared->kind = quant_kind;
        prepared->group_size = weight->quant.group_size;
        prepared->rows = rows;
        prepared->cols = cols;
        prepared->values = nullptr;
        prepared->qdata = qdata;
        prepared->scales = static_cast<uint16_t*>(scale_mem);
        *out = prepared;
        return KESTREL_OK;
    });
}

KestrelStatus api_prepared_weight_destroy(KestrelPreparedWeight* weight) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(weight, kMagicWeight)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (weight->context != nullptr) {
            cudaSetDevice(weight->context->device_index);
        }
        cudaError_t first_error = cudaSuccess;
        auto free_one = [&](void* pointer) {
            if (pointer == nullptr) {
                return;
            }
            cudaError_t error = cudaFree(pointer);
            if (first_error == cudaSuccess && error != cudaSuccess) {
                first_error = error;
            }
        };
        free_one(weight->values);
        free_one(weight->qdata);
        free_one(weight->scales);
        weight->magic = 0;
        weight->values = nullptr;
        weight->qdata = nullptr;
        weight->scales = nullptr;
        delete weight;
        return cuda_to_status(first_error);
    });
}

}  // namespace kestrel_nvidia
