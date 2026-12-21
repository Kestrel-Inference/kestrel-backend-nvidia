// SPDX-License-Identifier: Apache-2.0

// Numeric check for grouped W4 attention with non-contiguous KV pages.
#include "glimmer_attention_w4.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using namespace kestrel_nvidia;
constexpr int heads = 8, dim = 128, rows = 17, count = rows * heads * dim;
constexpr int blocks = 257, length = blocks * 16 - 3;
constexpr int row_bytes = 72;

template<class T>
T* allocate(size_t n) {
    T* data = nullptr;
    if (cudaMallocManaged(&data, n * sizeof(T)) != cudaSuccess) {
        std::abort();
    }
    return data;
}

float sample(int index, int d, int seed) {
    return static_cast<float>(((index * 31 + d * 17 + seed * 29 + index * d) % 16) - 8) *
           (1.0f / 32.0f);
}

void fill(uint8_t* table, int seed) {
    for (int index = 0; index < blocks * 16 * 2; ++index) {
        auto* row = table + index * row_bytes;
        for (int g = 0; g < 4; ++g) {
            row[g * 2] = 0;
            row[g * 2 + 1] = 0x28;
        }
        for (int d = 0; d < dim; d += 2) {
            const int lo = static_cast<int>(sample(index,d,seed)*32) & 15;
            const int hi = static_cast<int>(sample(index,d+1,seed)*32) & 15;
            row[8 + d/2] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

bool run(GlimmerAttentionParams p, int window, int tokens, bool split) {
    p.sliding_window = window;
    p.decode = tokens == 1;
    p.num_tokens = tokens;
    if (split) {
        glimmer_attention_w4_128<8><<<tokens * heads,256>>>(p);
    } else {
        glimmer_attention_w4_128<1><<<(tokens * heads + 3) / 4,128>>>(p);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    auto* q = static_cast<const __nv_bfloat16*>(p.q);
    auto* out = static_cast<__nv_bfloat16*>(p.out);
    float worst = 0;
    for (int pair=0; pair<tokens*heads; ++pair) {
        int end = length - tokens + pair / heads + 1;
        int start = window > 0 && end > window ? end - window : 0;
        double sum[dim] = {};
        double z = 0;
        for (int i=start; i<end; ++i) {
            int idx = (p.block_table[i/16]*16 + i%16)*2 + (pair%heads)/4;
            double dot = 0;
            for (int d=0; d<dim; ++d) dot += __bfloat162float(q[pair*dim+d]) * sample(idx,d,1);
            double prob = std::exp(dot*p.softmax_scale);
            z += prob;
            for (int d=0; d<dim; ++d) sum[d] += prob * sample(idx,d,2);
        }
        for (int d=0; d<dim; ++d) {
            float error = std::abs(__bfloat162float(out[pair*dim+d])-static_cast<float>(sum[d]/z));
            if (!std::isfinite(error)) return false;
            worst = std::fmax(worst,error);
        }
    }
    std::printf("rows=%d window=%d split=%d max_abs=%g\n",tokens,window,split,worst);
    return worst < 0.001f;
}
}

int main() {
    auto* q = allocate<__nv_bfloat16>(count);
    auto* out = allocate<__nv_bfloat16>(count);
    auto* k = allocate<uint8_t>(blocks * 16 * 2 * row_bytes);
    auto* v = allocate<uint8_t>(blocks * 16 * 2 * row_bytes);
    auto* table = allocate<int32_t>(blocks);
    auto* lens = allocate<uint32_t>(2);
    lens[0]=length;
    lens[1]=rows;
    for (int i=0; i<blocks; ++i) table[i]=blocks-1-i;
    for (int i=0; i<count; ++i) q[i]=__float2bfloat16(sample(i/dim,i%dim,3));
    fill(k,1);
    fill(v,2);
    kestrel_nvidia::GlimmerAttentionParams p{q,k,v,out,table,lens,lens+1,rows,1,blocks,blocks,heads,2,dim,16,4,16,row_bytes,KESTREL_DTYPE_BF16,KESTREL_GLIMMER_KV_QUANT_W4,0.08838835f,0,0};
    bool ok=true;
    for (int window : {0,1,2048}) {
        for (int tokens : {1,rows}) {
            for (bool split : {false,true}) ok=run(p,window,tokens,split) && ok;
        }
    }
    cudaFree(q);
    cudaFree(out);
    cudaFree(k);
    cudaFree(v);
    cudaFree(table);
    cudaFree(lens);
    return ok?0:1;
}
