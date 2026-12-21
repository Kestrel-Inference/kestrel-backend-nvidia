// SPDX-License-Identifier: Apache-2.0
// Exercise the real plugin ABI, including validation and its final stream sync.
#include "types.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int experts = 8;
constexpr int hidden = 2048;
constexpr int intermediate = 512;
constexpr int bytes_per_expert = 3 * intermediate * hidden * 9 / 16 + 8;
static_assert(bytes_per_expert == 1769480);

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "Failed: %s\n", what);
        std::exit(1);
    }
}

struct Matrix {
    std::vector<uint8_t> data, scales;

    KestrelHostQuantMatrix make(unsigned rows, unsigned cols, unsigned key) {
        data.resize(rows * cols / 2);
        scales.resize(rows * cols / 16 + sizeof(float));
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<uint8_t>((i ^ (i >> 13) ^ key) * 37);
        }
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = (i + key) % 90;
        const float scale = float(key + 1) / 16.0f;
        std::memcpy(scales.data() + scales.size() - sizeof(scale), &scale, sizeof(scale));
        return {sizeof(KestrelHostQuantMatrix), KESTREL_QUANT_NVFP4, rows, cols,
                16, 0, key, data.data(), scales.data(), data.size(), scales.size()};
    }
};

void compare(const void* device, unsigned slot, const void* host, size_t bytes) {
    std::vector<uint8_t> readback(bytes);
    const auto* src = static_cast<const uint8_t*>(device) + slot * bytes;
    require(cudaMemcpy(readback.data(), src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
            "readback");
    require(std::memcmp(readback.data(), host, bytes) == 0, "expert bytes");
}

void verify(const KestrelExpertPool& pool, const KestrelExpertUpload& entry) {
    const auto& gate = entry.gate_up;
    const auto& down = entry.down;
    compare(pool.gate_up_data, entry.slot, gate.data, gate.data_bytes);
    compare(pool.down_data, entry.slot, down.data, down.data_bytes);
    compare(pool.gate_up_scales, entry.slot, gate.scales, gate.scales_bytes - 4);
    compare(pool.down_scales, entry.slot, down.scales, down.scales_bytes - 4);
    compare(pool.gate_up_global_scales, entry.slot,
            static_cast<const uint8_t*>(gate.scales) + gate.scales_bytes - 4, 4);
    compare(pool.down_global_scales, entry.slot,
            static_cast<const uint8_t*>(down.scales) + down.scales_bytes - 4, 4);
}

void check_partial_chunk(const KestrelBackendApi& api, KestrelContext* context,
                         KestrelStream* stream) {
    constexpr unsigned width = intermediate + 16;
    KestrelExpertPool* pool = nullptr;
    require(api.expert_pool_create(context, 1, 2 * width, hidden, hidden, width,
                                   KESTREL_QUANT_NVFP4, 16, &pool) == KESTREL_OK,
            "create pool with partial final chunks");
    Matrix gate, down;
    KestrelExpertUpload entry{sizeof(KestrelExpertUpload), 0,
                              gate.make(2 * width, hidden, 17), down.make(hidden, width, 18)};
    require(api.expert_pool_upload(context, stream, pool, 0, &entry.gate_up,
                                   &entry.down) == KESTREL_OK, "single upload");
    verify(*pool, entry);
    require(api.expert_pool_destroy(pool) == KESTREL_OK, "destroy partial pool");
}
}  // namespace

int main() {
    KestrelPluginInfo info{};
    info.struct_size = sizeof(info);
    KestrelPlugin* plugin = nullptr;
    const KestrelBackendApi* api = nullptr;
    KestrelContext* context = nullptr;
    KestrelStream* stream = nullptr;
    KestrelExpertPool* pool = nullptr;
    require(kestrel_plugin_query_v1(1, 0, &info) == KESTREL_OK, "query");
    require(kestrel_plugin_open_v1(1, 0, &info, &plugin, &api) == KESTREL_OK, "open");
    require(api->context_create(plugin, 0, &context) == KESTREL_OK, "context");
    require(api->stream_create(context, &stream) == KESTREL_OK, "stream");
    check_partial_chunk(*api, context, stream);
    require(api->expert_pool_create(context, experts, 2 * intermediate, hidden,
                                    hidden, intermediate, KESTREL_QUANT_NVFP4,
                                    16, &pool) == KESTREL_OK, "create pool");

    std::array<Matrix, 2 * experts> matrices;
    std::array<KestrelExpertUpload, experts> uploads{};
    for (unsigned i = 0; i < experts; ++i) {
        uploads[i] = {sizeof(KestrelExpertUpload), (i * 3) % experts,
                      matrices[2 * i].make(2 * intermediate, hidden, 2 * i),
                      matrices[2 * i + 1].make(hidden, intermediate, 2 * i + 1)};
    }
    const auto upload = [&](int count) {
        require(api->expert_pool_upload_batch(context, stream, pool, uploads.data(),
                                               count) == KESTREL_OK, "upload batch");
    };
    upload(experts);
    auto invalid = uploads;
    invalid.front().gate_up.data = uploads[1].gate_up.data;
    invalid.back().down.scales_bytes--;
    require(api->expert_pool_upload_batch(context, stream, pool, invalid.data(), experts)
            == KESTREL_ERR_INVALID_ARG, "invalid final matrix");
    for (const auto& entry : uploads) verify(*pool, entry);
    for (int pinned : {0, 1}) {
        if (pinned) {
            for (auto& matrix : matrices) {
                matrix.data.back() ^= 0x55;
                require(cudaHostRegister(matrix.data.data(), matrix.data.size(), 0) == cudaSuccess,
                        "register host data");
            }
        }
        for (int count : {1, 4, experts}) {
            std::vector<double> times;
            for (int i = 0; i < 110; ++i) {
                using Clock = std::chrono::steady_clock;
                auto start = Clock::now();
                upload(count);
                auto elapsed = Clock::now() - start;
                if (i >= 10) {
                    times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
                }
            }
            std::sort(times.begin(), times.end());
            std::printf("data_pinned=%d experts=%d bytes=%d p50_us=%.2f p95_us=%.2f GB/s=%.3f\n",
                        pinned, count, bytes_per_expert * count, times[50], times[95],
                        bytes_per_expert * count / (times[50] * 1000));
        }
        if (pinned) {
            for (auto& matrix : matrices) {
                require(cudaHostUnregister(matrix.data.data()) == cudaSuccess, "unregister host data");
            }
        }
        for (const auto& entry : uploads) verify(*pool, entry);
    }
    require(api->expert_pool_destroy(pool) == KESTREL_OK, "destroy pool");
    require(api->stream_destroy(stream) == KESTREL_OK, "destroy stream");
    require(api->context_destroy(context) == KESTREL_OK, "destroy context");
    require(api->plugin_release(plugin) == KESTREL_OK, "release plugin");
}
