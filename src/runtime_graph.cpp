#include "api_functions.h"
#include "types.h"

#include <mutex>

namespace kestrel_nvidia {

KestrelStatus api_stream_begin_capture(KestrelContext* context,
                                      KestrelStream* stream) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        std::lock_guard<std::mutex> lock(stream->mutex);
        if (stream->capturing.load(std::memory_order_acquire)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        stream->capturing.store(true, std::memory_order_release);
        cudaError_t error = cudaStreamBeginCapture(
            stream->cuda_stream, cudaStreamCaptureModeThreadLocal);
        if (error != cudaSuccess) {
            stream->capturing.store(false, std::memory_order_release);
            return cuda_to_status(error);
        }
        return KESTREL_OK;
    });
}

KestrelStatus api_stream_end_capture(KestrelContext* context,
                                    KestrelStream* stream,
                                    KestrelGraph** out) {
    return guarded([&]() -> KestrelStatus {
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        *out = nullptr;
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        std::lock_guard<std::mutex> lock(stream->mutex);
        if (!stream->capturing.load(std::memory_order_acquire)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        cudaGraph_t graph = nullptr;
        cudaError_t error = cudaStreamEndCapture(stream->cuda_stream, &graph);
        if (error == cudaErrorStreamCaptureWrongThread) {
            return cuda_to_status(error);
        }
        stream->capturing.store(false, std::memory_order_release);
        if (error != cudaSuccess) {
            if (graph != nullptr) {
                (void)cudaGraphDestroy(graph);
            }
            return cuda_to_status(error);
        }
        if (graph == nullptr) {
            (void)cudaGetLastError();
            return KESTREL_ERR_DEVICE;
        }
        cudaGraphExec_t exec = nullptr;
        error = cudaGraphInstantiate(&exec, graph, 0);
        cudaError_t destroy_error = cudaGraphDestroy(graph);
        if (error == cudaSuccess) {
            error = destroy_error;
        }
        if (error != cudaSuccess) {
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
            }
            return cuda_to_status(error);
        }
        KestrelGraph* handle = nullptr;
        try {
            handle = new KestrelGraph();
        } catch (...) {
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
            }
            throw;
        }
        handle->magic = kMagicGraph;
        handle->context = context;
        handle->exec = exec;
        *out = handle;
        return KESTREL_OK;
    });
}

KestrelStatus api_graph_launch(KestrelContext* context,
                              KestrelStream* stream,
                              KestrelGraph* graph) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        status = validate_context_graph(context, graph);
        if (status != KESTREL_OK) {
            return status;
        }
        std::lock_guard<std::mutex> lock(stream->mutex);
        if (stream->capturing.load(std::memory_order_acquire)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        cudaError_t error = cudaGraphLaunch(graph->exec, stream->cuda_stream);
        return cuda_to_status(error);
    });
}

KestrelStatus api_graph_destroy(KestrelGraph* graph) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(graph, kMagicGraph)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (graph->context != nullptr) {
            cudaSetDevice(graph->context->device_index);
        }
        cudaError_t error = graph->exec != nullptr
                                ? cudaGraphExecDestroy(graph->exec)
                                : cudaSuccess;
        graph->magic = 0;
        graph->context = nullptr;
        graph->exec = nullptr;
        delete graph;
        return cuda_to_status(error);
    });
}

}  // namespace kestrel_nvidia