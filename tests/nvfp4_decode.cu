// SPDX-License-Identifier: Apache-2.0
// Compile with nvcc -Iabi/include -Isrc -arch=sm_120 '-DKESTREL_NVIDIA_ARCH_STR="sm_120"' tests/nvfp4_decode.cu.
#include "native_quant.cuh"
#include <cmath>
#include <cstdio>

__global__ void decode(float* result) {
    const unsigned i = threadIdx.x;
    result[i] = kestrel_nvidia::native_decode_e4m3(static_cast<uint8_t>(i));
    result[i + 256] = kestrel_nvidia::native_decode_e2m1(static_cast<uint8_t>(i));
}

__global__ void quad_check(int* failures) {
    const unsigned packed = blockIdx.x * blockDim.x + threadIdx.x;
    float values[4];
    kestrel_nvidia::native_e2m1_quad(packed, values);
    for (int j = 0; j < 4; ++j) {
        const float reference = kestrel_nvidia::native_decode_e2m1(
            static_cast<uint8_t>(packed >> (j * 4)));
        if (__float_as_uint(values[j]) != __float_as_uint(reference)) {
            atomicAdd(failures, 1);
        }
    }
}

int main() {
    int* failures = nullptr;
    if (cudaMallocManaged(&failures, sizeof(int)) != cudaSuccess) {
        return 1;
    }
    *failures = 0;
    quad_check<<<256, 256>>>(failures);
    if (cudaDeviceSynchronize() != cudaSuccess || *failures != 0) {
        cudaFree(failures);
        return 1;
    }
    cudaFree(failures);
    float* result = nullptr;
    if (cudaMallocManaged(&result, 512 * sizeof(float)) != cudaSuccess) {
        return 1;
    }
    decode<<<1, 256>>>(result);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(result);
        return 1;
    }
    constexpr float fp4[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    int errors = 0;
    for (unsigned i = 0; i < 256; ++i) {
        const int exp = static_cast<int>((i >> 3) & 15u);
        const int frac = static_cast<int>(i & 7u);
        const float fp8 = exp == 0 ? std::ldexp(float(frac), -9)
                                    : std::ldexp(float(8 + frac), exp - 10);
        const float scale = (i & 128u) ? -fp8 : fp8;
        const float code = (i & 8u) ? -fp4[frac] : fp4[frac];
        const bool nan = (i & 127u) == 127u;
        if ((nan ? !std::isnan(result[i]) : result[i] != scale) ||
            std::signbit(result[i]) != std::signbit(scale) ||
            result[i + 256] != code ||
            std::signbit(result[i + 256]) != std::signbit(code)) {
            ++errors;
        }
    }
    cudaFree(result);
    std::printf("NVFP4 decode mismatches: %d\n", errors);
    return errors != 0;
}
