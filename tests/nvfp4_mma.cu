// SPDX-License-Identifier: Apache-2.0
// Compare BF16 MMA tile shapes with scalar FP32 dequantization.
#include "kernels.h"
#include "nvfp4_mma.cuh"

#include <cmath>
#include <cstdio>

namespace {
using namespace kestrel_nvidia;
using T = __nv_bfloat16;
constexpr int channels = 336;
constexpr int max_batch = 257;
constexpr int max_width = 6656;

__global__ void initialize(T* input, uint8_t* codes, uint8_t* scales) {
    for (unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
         i < max_batch * max_width; i += blockDim.x * gridDim.x) {
        const unsigned mixed = (i * 1664525u + 1013904223u) ^ ((i * 11939u) >> 3);
        if (i < channels * max_width / 2) {
            codes[i] = static_cast<uint8_t>(mixed >> 16);
        }
        if (i < channels * max_width / 16) {
            scales[i] = static_cast<uint8_t>(mixed % 91);
        }
        input[i] = __float2bfloat16(static_cast<float>(int(mixed % 401) - 200) / 401.0f);
    }
}

__global__ void reference(const T* a, WeightDesc w, float* out, int k, int m) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * m) {
        return;
    }
    float value = 0;
    for (int j = 0; j < k; ++j) {
        value = fmaf(native_nvfp4_weight_at(w, i % channels, j, k),
                     to_float(a[(i / channels) * k + j]), value);
    }
    out[i] = value;
}

bool compare(const T* a, WeightDesc w, T* out, float* ref, int k, int m) {
    const int rows = m >= 32 ? 32 : 16;
    const dim3 grid(channels / 16, (m + rows - 1) / rows);
    const int count = m * channels;
    // A sentinel catches ragged tile writes beyond the last real token.
    if (cudaMemset(out, 0xff, (max_batch + 1) * channels * sizeof(T)) != cudaSuccess) {
        return false;
    }
    if (m <= 8) {
        nvfp4_mma<1><<<grid, 256>>>(a, w, out, m, channels, k);
    } else if (m >= 32) {
        nvfp4_mma<4><<<grid, 256>>>(a, w, out, m, channels, k);
    } else {
        nvfp4_mma<2><<<grid, 256>>>(a, w, out, m, channels, k);
    }
    reference<<<(count + 127) / 128, 128>>>(a, w, ref, k, m);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        return false;
    }
    double square = 0;
    double norm = 0;
    for (int i = 0; i < count; ++i) {
        const double diff = static_cast<float>(out[i]) - ref[i];
        square += diff * diff;
        norm += static_cast<double>(ref[i]) * ref[i];
    }
    for (int i = count; i < (max_batch + 1) * channels; ++i) {
        if (!std::isnan(static_cast<float>(out[i]))) {
            return false;
        }
    }
    const double relative = std::sqrt(square / norm);
    std::printf("m=%d k=%d relative_l2=%.6f\n", m, k, relative);
    return relative < 0.003;
}
}  // namespace

int main() {
    T *input = nullptr, *output = nullptr;
    uint8_t *codes = nullptr, *scales = nullptr;
    float* ref = nullptr;
    if (cudaMalloc(&codes, channels * max_width / 2) != cudaSuccess ||
        cudaMalloc(&scales, channels * max_width / 16) != cudaSuccess ||
        cudaMalloc(&input, max_width * max_batch * sizeof(T)) != cudaSuccess ||
        cudaMallocManaged(&output, channels * (max_batch + 1) * sizeof(T)) != cudaSuccess ||
        cudaMallocManaged(&ref, channels * max_batch * sizeof(float)) != cudaSuccess) {
        return 1;
    }
    initialize<<<512, 256>>>(input, codes, scales);
    WeightDesc w{nullptr, codes, reinterpret_cast<uint16_t*>(scales),
                 KESTREL_QUANT_NVFP4, 16, 0.003f};
    bool ok = true;
    for (int k : {512, 576, max_width}) {
        for (int m : {2, 5, 8, 9, 13, 16, 17, 31, 32, 33, 63, 64, 65, 256, max_batch}) {
            ok = compare(input, w, output, ref, k, m) && ok;
        }
    }
    cudaFree(ref);
    cudaFree(output);
    cudaFree(input);
    cudaFree(scales);
    cudaFree(codes);
    return ok ? 0 : 1;
}
