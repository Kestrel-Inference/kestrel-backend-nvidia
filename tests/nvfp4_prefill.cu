// SPDX-License-Identifier: Apache-2.0
// Compare prefill tile heights on the same device, stream and packed weights.
#include "kernels.h"
#include "nvfp4_mma.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace kestrel_nvidia;
using T = __nv_bfloat16;

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

template <class U> U* allocate(size_t count) {
    U* result = nullptr;
    check(cudaMalloc(&result, count * sizeof(U)));
    return result;
}

__global__ void initialize(T* input, uint8_t* codes, uint8_t* scales,
                           int inputs, int weights) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < weights / 2 || i < inputs;
         i += gridDim.x * blockDim.x) {
        const unsigned mixed = (i * 1664525u + 1013904223u) ^ ((i * 11939u) >> 3);
        if (i < weights / 2) codes[i] = static_cast<uint8_t>(mixed >> 16);
        if (i < weights / 16) scales[i] = static_cast<uint8_t>(mixed % 91);
        if (i < inputs) {
            input[i] = __float2bfloat16(static_cast<float>(int(mixed % 401) - 200) / 401.0f);
        }
    }
}

template <int Tiles>
float measure(T* input, WeightDesc w, T* out, int m, int n, int k,
              cudaEvent_t start, cudaEvent_t stop) {
    constexpr int rows = Tiles * 8;
    constexpr int repeats = 6;
    const dim3 grid(n / 16, (m + rows - 1) / rows);
    check(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) {
        nvfp4_mma<Tiles><<<grid, 256>>>(input, w, out, m, n, k);
    }
    check(cudaGetLastError());
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    return ms * 1000 / repeats;
}

void compare(int n, int k) {
    constexpr int max_m = 256;
    T* a = allocate<T>(max_m * k);
    auto* codes = allocate<uint8_t>(n * k / 2);
    auto* scales = allocate<uint8_t>(n * k / 16);
    T* out = allocate<T>(max_m * n);
    initialize<<<512, 256>>>(a, codes, scales, max_m * k, n * k);
    check(cudaGetLastError());
    WeightDesc w{nullptr, codes, reinterpret_cast<uint16_t*>(scales),
                 KESTREL_QUANT_NVFP4, 16, 0.003f};
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int m : {32, 64, 256}) {
        std::vector<float> old, wide;
        std::vector<uint16_t> reference(m * n), actual(m * n);
        for (int i = 0; i < 12; ++i) {
            for (int j = 0; j < 2; ++j) {
                const bool bigger = (i + j) % 2 != 0;
                if (i == 0) check(cudaMemset(out, 0xff, m * n * sizeof(T)));
                const float us = bigger ? measure<4>(a, w, out, m, n, k, start, stop)
                                        : measure<2>(a, w, out, m, n, k, start, stop);
                if (i == 0) {
                    check(cudaMemcpy((bigger ? actual : reference).data(), out,
                                     m * n * sizeof(T), cudaMemcpyDeviceToHost));
                } else {
                    (bigger ? wide : old).push_back(us);
                }
            }
        }
        if (reference != actual) {
            std::fprintf(stderr, "output mismatch m=%d n=%d k=%d\n", m, n, k);
            std::exit(1);
        }
        std::sort(old.begin(), old.end());
        std::sort(wide.begin(), wide.end());
        const float before = old[old.size() / 2], after = wide[wide.size() / 2];
        std::printf("m=%d n=%d k=%d old_us=%.2f wide_us=%.2f speedup=%.3f\n",
                    m, n, k, before, after, before / after);
    }
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    check(cudaFree(out));
    check(cudaFree(scales));
    check(cudaFree(codes));
    check(cudaFree(a));
}
}  // namespace

int main() {
    compare(256, 6656);
    compare(4096, 6656);
    compare(6656, 4096);
    compare(39936, 6656);
    compare(6656, 19968);
}
