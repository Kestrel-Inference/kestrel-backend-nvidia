// Tensor-core int8 QSA decode attention for the Qwen4 geometry (d=256, 16 q
// heads, 2 kv heads, one sequence, up to 16 query rows).  Adapted from
// Basalt's qsa_dec_attn_body_verify.inc / NInfer sparse_gqa compact kernel:
// the 8 query heads of a KV head are the MMA's eight columns, K . Q^T and
// V^T . P run in fp16 with fp32 accumulation, INT8 codes are expanded to fp16
// in shared memory with their fp16 group scales, selected entries are split
// into deterministic per-row VSPAN (128) spans, and each span's partial is
// combined by a merge kernel.  Invalid selected entries are masked, duplicate
// entries are attended in order, and any nonfinite score or partial marks the
// span for an exact scalar replay in the merge kernel.
//
// Included from kernels_kv_int8.cu inside namespace kestrel_nvidia.
namespace {

constexpr int kQsaDecHd = 256;
constexpr int kQsaDecG = 8;
constexpr int kQsaDecNkv = 2;
constexpr int kQsaDecNsc = 4;
constexpr int kQsaDecScaleBytes = kQsaDecNkv * kQsaDecNsc * 2;  // 16
constexpr int kQsaDecTokenBytes =
    kQsaDecScaleBytes + kQsaDecNkv * kQsaDecHd;  // 528
constexpr int kQsaDecVt = 32;
constexpr int kQsaDecVspan = kQsaInt8DecodeSpan;  // 128
constexpr int kQsaDecVtps = kQsaDecVspan / kQsaDecVt;
constexpr int kQsaDecVrow = kQsaDecHd + 8;  // 264 halves
constexpr uint32_t kQsaDecInvalidRow = 0xFFFFFFFFu;

struct QsaInt8DecodeParams {
    const void* q;
    const uint8_t* k_cache;
    const uint8_t* v_cache;
    void* out;
    const int32_t* block_table;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    const int32_t* selected_indices;
    float* scratch;
    uint64_t num_tokens;
    uint64_t num_seqs;
    uint64_t max_blocks;
    uint64_t block_size;
    uint64_t selected_width;
    uint64_t n_chunks;
    uint64_t scratch_stride;
    float softmax_scale;
};

__device__ __forceinline__ void qsa_dec_cp_async16(void* smem,
                                                   const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
                 "l"(gmem));
}

__device__ __forceinline__ void qsa_dec_cp_async8(void* smem,
                                                  const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s),
                 "l"(gmem));
}

__device__ __forceinline__ void qsa_dec_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void qsa_dec_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void qsa_dec_wait_pending(int pending) {
    switch (pending) {
        case 0:
            qsa_dec_cp_async_wait<0>();
            break;
        case 1:
            qsa_dec_cp_async_wait<1>();
            break;
        case 2:
            qsa_dec_cp_async_wait<2>();
            break;
        case 3:
            qsa_dec_cp_async_wait<3>();
            break;
        case 4:
            qsa_dec_cp_async_wait<4>();
            break;
        case 5:
            qsa_dec_cp_async_wait<5>();
            break;
        case 6:
            qsa_dec_cp_async_wait<6>();
            break;
        default:
            qsa_dec_cp_async_wait<7>();
            break;
    }
}

__device__ __forceinline__ void qsa_dec_ldsm_x4(uint32_t (&r)[4],
                                                const void* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
}

__device__ __forceinline__ void qsa_dec_ldsm_x4_t(uint32_t (&r)[4],
                                                  const void* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
        "{%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
}

__device__ __forceinline__ void qsa_dec_mma(float* d, const uint32_t* a,
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float qsa_dec_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t qsa_dec_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 qsa_dec_expand8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits =
            __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes =
            __hsub2(*reinterpret_cast<const __half2*>(&bits),
                    *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

template <typename T>
__device__ __forceinline__ uint32_t qsa_dec_load_q_pair(const T* ptr) {
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f = __bfloat1622float2(v);
        const __half2 h = __floats2half2_rn(f.x, f.y);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        return raw;
    }
}

__device__ __forceinline__ uint64_t qsa_dec_seq_of_token(
    const QsaInt8DecodeParams& p, uint64_t token) {
    uint64_t cursor = 0;
    for (uint64_t seq = 0; seq < p.num_seqs; ++seq) {
        const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
        if (token < cursor + qlen) {
            return seq;
        }
        cursor += qlen;
    }
    return p.num_seqs;
}

__device__ __forceinline__ uint32_t qsa_dec_resolve_row(
    const QsaInt8DecodeParams& p, const int32_t* block_row, int32_t entry,
    uint64_t seq_len, bool bs_pow2, unsigned bs_shift) {
    if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
        return kQsaDecInvalidRow;
    }
    const uint64_t pos = static_cast<uint64_t>(entry);
    const uint64_t block_pos =
        bs_pow2 ? (pos >> bs_shift) : (pos / p.block_size);
    const uint64_t off = bs_pow2 ? (pos & (p.block_size - 1))
                                 : (pos % p.block_size);
    const uint64_t bid =
        static_cast<uint64_t>(__ldg(block_row + block_pos));
    const uint64_t r = bid * p.block_size + off;
    return r <= 0xFFFFFFFEull ? static_cast<uint32_t>(r)
                              : kQsaDecInvalidRow;
}

__device__ __forceinline__ void qsa_dec_unpack8(const uint8_t* ptr,
                                                float out[8]) {
    const uint2 w = *reinterpret_cast<const uint2*>(ptr);
    out[0] = static_cast<float>(static_cast<int8_t>(w.x & 0xFFu));
    out[1] = static_cast<float>(static_cast<int8_t>((w.x >> 8) & 0xFFu));
    out[2] = static_cast<float>(static_cast<int8_t>((w.x >> 16) & 0xFFu));
    out[3] = static_cast<float>(static_cast<int8_t>((w.x >> 24) & 0xFFu));
    out[4] = static_cast<float>(static_cast<int8_t>(w.y & 0xFFu));
    out[5] = static_cast<float>(static_cast<int8_t>((w.y >> 8) & 0xFFu));
    out[6] = static_cast<float>(static_cast<int8_t>((w.y >> 16) & 0xFFu));
    out[7] = static_cast<float>(static_cast<int8_t>((w.y >> 24) & 0xFFu));
}

template <int STG, int VT>
struct QsaDecSmem {
    static_assert(STG >= 1 && STG <= 4, "STG");
    static_assert(VT == 16 || VT == 32, "VT");
    alignas(16) int8_t kc[STG][VT][kQsaDecHd];
    alignas(16) int8_t vc[STG][VT][kQsaDecHd];
    alignas(16) uint16_t ks[STG][VT][kQsaDecNsc];
    alignas(16) uint16_t vs[STG][VT][kQsaDecNsc];
    alignas(16) __half tile[VT][kQsaDecVrow];
    uint32_t row[kQsaDecVspan];
};

struct QsaDecCombine {
    float acc[1][kQsaDecG][kQsaDecHd];
    float m[1][kQsaDecG];
    float l[1][kQsaDecG];
    int bad;
};

template <typename T, int NW, int STG, int VT>
__global__ void __launch_bounds__(32 * NW) qsa_int8_decode_verify_kernel(
    QsaInt8DecodeParams p) {
    using Sm = QsaDecSmem<STG, VT>;
    constexpr int kWarpSlots = VT / 16;
    static_assert(NW >= kWarpSlots, "NW");
    static_assert(kWarpSlots == 1 || kWarpSlots == 2, "slots");
    static_assert(sizeof(QsaDecCombine) <= sizeof(Sm), "combine overlay");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Sm& sm = *reinterpret_cast<Sm*>(smem_raw);
    constexpr int NT = 32 * NW;
    const int span = blockIdx.x;
    const int kvh = blockIdx.y;
    const int row_idx = blockIdx.z;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    if (row_idx >= static_cast<int>(p.num_tokens)) {
        return;
    }
    const int width = static_cast<int>(p.selected_width);
    const int e0 = span * kQsaDecVspan;
    if (e0 >= width) {
        return;
    }
    const int n_here = min(kQsaDecVspan, width - e0);
    const int ntiles =
        min(kQsaDecVspan / VT, (n_here + VT - 1) / VT);
    const uint64_t row_seq = qsa_dec_seq_of_token(p, static_cast<uint64_t>(row_idx));
    const uint64_t seq_len =
        row_seq < p.num_seqs ? static_cast<uint64_t>(p.seq_lens[row_seq]) : 0u;
    const int32_t* block_row =
        p.block_table + row_seq * p.max_blocks;
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(
                      __ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    const int32_t* sel =
        p.selected_indices + static_cast<uint64_t>(row_idx) * p.selected_width;
    for (int j = t; j < ntiles * VT; j += NT) {
        uint32_t rr = kQsaDecInvalidRow;
        if (e0 + j < width) {
            const int32_t entry = __ldg(sel + e0 + j);
            rr = qsa_dec_resolve_row(p, block_row, entry, seq_len, bs_pow2,
                                     bs_shift);
        }
        sm.row[j] = rr;
    }

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int w = warp & (kWarpSlots - 1);
    const bool live = warp < kWarpSlots;
    uint32_t qf[kQsaDecHd / 16][2];
    if (live) {
        const T* q = static_cast<const T*>(p.q) +
                     (static_cast<uint64_t>(row_idx) * 16u +
                      static_cast<uint64_t>(kvh) * kQsaDecG +
                      static_cast<uint64_t>(gid)) *
                         kQsaDecHd +
                     2u * lid;
#pragma unroll
        for (int k = 0; k < kQsaDecHd / 16; ++k) {
            qf[k][0] = qsa_dec_load_q_pair(q + 16 * k);
            qf[k][1] = qsa_dec_load_q_pair(q + 16 * k + 8);
        }
    }

    auto stage = [&](int i, bool key) {
        const int st = i % STG;
        const uint32_t* rr = sm.row + i * VT;
        int8_t(*dst)[kQsaDecHd] = key ? sm.kc[st] : sm.vc[st];
        uint16_t(*dsc)[kQsaDecNsc] = key ? sm.ks[st] : sm.vs[st];
        const uint8_t* src = key ? p.k_cache : p.v_cache;
        const uint64_t scale_off =
            static_cast<uint64_t>(kvh) * kQsaDecNsc * 2u;
        const uint64_t code_off = kQsaDecScaleBytes +
                                  static_cast<uint64_t>(kvh) * kQsaDecHd;
        for (int j = t; j < VT * (kQsaDecHd / 16); j += NT) {
            const int c = j / (kQsaDecHd / 16);
            const int o = j % (kQsaDecHd / 16);
            const uint32_t r = rr[c];
            if (r != kQsaDecInvalidRow) {
                qsa_dec_cp_async16(
                    &dst[c][o * 16],
                    src + static_cast<uint64_t>(r) * kQsaDecTokenBytes +
                        code_off + o * 16);
            } else {
                *reinterpret_cast<uint4*>(&dst[c][o * 16]) =
                    make_uint4(0, 0, 0, 0);
            }
        }
        for (int c = t; c < VT; c += NT) {
            const uint32_t r = rr[c];
            if (r != kQsaDecInvalidRow) {
                qsa_dec_cp_async8(
                    &dsc[c][0],
                    src + static_cast<uint64_t>(r) * kQsaDecTokenBytes +
                        scale_off);
            } else {
                *reinterpret_cast<uint2*>(&dsc[c][0]) = make_uint2(0, 0);
            }
        }
    };
    auto expand = [&](int i, bool key) {
        const int st = i % STG;
        const int8_t(*src)[kQsaDecHd] = key ? sm.kc[st] : sm.vc[st];
        const uint16_t(*sc)[kQsaDecNsc] = key ? sm.ks[st] : sm.vs[st];
        for (int j = t; j < VT * (kQsaDecHd / 8); j += NT) {
            const int c = j / (kQsaDecHd / 8);
            const int o = j % (kQsaDecHd / 8);
            const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
            *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) = qsa_dec_expand8(
                packed, __ushort_as_half(sc[c][o / 8]));
        }
    };

    const float S = p.softmax_scale * 1.4426950408889634f;
    const float NEG = -INFINITY;
    float acc[kQsaDecHd / 16][4];
#pragma unroll
    for (int n = 0; n < kQsaDecHd / 16; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    }
    float m_run[2] = {NEG, NEG};
    float l_run[2] = {0.0f, 0.0f};
    int bad = 0;
    __syncthreads();
    const int pro = min(STG, ntiles);
    for (int j = 0; j < pro; ++j) {
        stage(j, true);
        qsa_dec_cp_async_commit();
        stage(j, false);
        qsa_dec_cp_async_commit();
    }
#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int issued = 2 * min(ntiles, STG + i);
        qsa_dec_wait_pending(issued - (2 * i + 1));
        __syncthreads();
        expand(i, true);
        __syncthreads();
        const bool more = i + STG < ntiles;
        if (more) {
            stage(i + STG, true);
            qsa_dec_cp_async_commit();
        }
        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        if (live) {
            float sq[4][4] = {};
#pragma unroll
            for (int k = 0; k < kQsaDecHd / 16; ++k) {
                uint32_t af[4];
                qsa_dec_ldsm_x4(
                    af, &sm.tile[w * 16 + (lane & 7) +
                                  ((lane >> 3) & 1) * 8]
                                 [k * 16 + (lane >> 4) * 8]);
                qsa_dec_mma(sq[k & 3], af, qf[k][0], qf[k][1]);
            }
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);
            }
            const uint32_t r0 = sm.row[i * VT + w * 16 + gid];
            const uint32_t r1 = sm.row[i * VT + w * 16 + gid + 8];
            const bool v0 = r0 != kQsaDecInvalidRow;
            const bool v1 = r1 != kQsaDecInvalidRow;
            const float x0 = v0 ? sc[0] * S : NEG;
            const float x1 = v0 ? sc[1] * S : NEG;
            const float x2 = v1 ? sc[2] * S : NEG;
            const float x3 = v1 ? sc[3] * S : NEG;
            if (v0 && (!isfinite(x0) || !isfinite(x1))) {
                bad = 1;
            }
            if (v1 && (!isfinite(x2) || !isfinite(x3))) {
                bad = 1;
            }
            float mx0 = fmaxf(x0, x2);
            float mx1 = fmaxf(x1, x3);
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
            }
            const float mn0 = fmaxf(m_run[0], mx0);
            const float mn1 = fmaxf(m_run[1], mx1);
            const float b0 = mn0 == NEG ? 0.0f : mn0;
            const float b1 = mn1 == NEG ? 0.0f : mn1;
            al[0] = mn0 == NEG ? 1.0f : qsa_dec_ex2(m_run[0] - mn0);
            al[1] = mn1 == NEG ? 1.0f : qsa_dec_ex2(m_run[1] - mn1);
            m_run[0] = mn0;
            m_run[1] = mn1;
            const float p0 = qsa_dec_ex2(x0 - b0);
            const float p1 = qsa_dec_ex2(x1 - b1);
            const float p2 = qsa_dec_ex2(x2 - b0);
            const float p3 = qsa_dec_ex2(x3 - b1);
            l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
            l_run[1] = fmaf(l_run[1], al[1], p1 + p3);
            const uint32_t pk0 = qsa_dec_pack_h2(p0, p1);
            const uint32_t pk1 = qsa_dec_pack_h2(p2, p3);
            const int src = lid * 8 + gid / 2;
            const unsigned sel_perm = (gid & 1) ? 0x7632u : 0x5410u;
            pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src),
                                __shfl_sync(0xffffffffu, pk0, src + 4),
                                sel_perm);
            pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src),
                                __shfl_sync(0xffffffffu, pk1, src + 4),
                                sel_perm);
        }
        qsa_dec_wait_pending(issued + (more ? 1 : 0) - (2 * i + 2));
        __syncthreads();
        expand(i, false);
        __syncthreads();
        if (more) {
            stage(i + STG, false);
            qsa_dec_cp_async_commit();
        }
        if (live) {
#pragma unroll
            for (int n = 0; n < kQsaDecHd / 16; ++n) {
                acc[n][0] *= al[0];
                acc[n][1] *= al[1];
                acc[n][2] *= al[0];
                acc[n][3] *= al[1];
                uint32_t af[4];
                qsa_dec_ldsm_x4_t(
                    af, &sm.tile[w * 16 + (lane & 7) + (lane >> 4) * 8]
                                 [n * 16 + ((lane >> 3) & 1) * 8]);
                qsa_dec_mma(acc[n], af, pb[0], pb[1]);
            }
        }
    }
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
        l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
    }
    int any_bad = 0;
    if (live) {
        any_bad = __any_sync(0xffffffffu, bad);
    }
    float w0[2] = {1.0f, 1.0f};
    float w1[2] = {0.0f, 0.0f};
    float mc[2] = {m_run[0], m_run[1]};
    QsaDecCombine* cb_ptr = nullptr;
    if constexpr (kWarpSlots == 2) {
        QsaDecCombine& cb = *reinterpret_cast<QsaDecCombine*>(smem_raw);
        cb_ptr = &cb;
        __syncthreads();
        if (live && w == 1) {
#pragma unroll
            for (int n = 0; n < kQsaDecHd / 16; ++n) {
                cb.acc[0][2 * lid][16 * n + gid] = acc[n][0];
                cb.acc[0][2 * lid + 1][16 * n + gid] = acc[n][1];
                cb.acc[0][2 * lid][16 * n + gid + 8] = acc[n][2];
                cb.acc[0][2 * lid + 1][16 * n + gid + 8] = acc[n][3];
            }
            if (gid == 0) {
                cb.m[0][2 * lid] = m_run[0];
                cb.m[0][2 * lid + 1] = m_run[1];
                cb.l[0][2 * lid] = l_run[0];
                cb.l[0][2 * lid + 1] = l_run[1];
            }
            if (lane == 0) {
                cb.bad = any_bad;
            }
        }
        __syncthreads();
        if (!live || w != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float m1 = cb.m[0][2 * lid + j];
            const float l1 = cb.l[0][2 * lid + j];
            mc[j] = fmaxf(m_run[j], m1);
            w0[j] = l_run[j] > 0.0f ? qsa_dec_ex2(m_run[j] - mc[j]) : 0.0f;
            w1[j] = l1 > 0.0f ? qsa_dec_ex2(m1 - mc[j]) : 0.0f;
            l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
        }
    } else {
        if (!live) {
            return;
        }
    }
    float* part_acc = p.scratch + static_cast<uint64_t>(row_idx) * p.scratch_stride;
    float* part_m = part_acc + p.n_chunks * kQsaDecNkv * kQsaDecG * kQsaDecHd;
    float* part_l = part_m + p.n_chunks * kQsaDecNkv * kQsaDecG;
    int* part_flag = reinterpret_cast<int*>(
        part_l + p.n_chunks * kQsaDecNkv * kQsaDecG);
    const int slot = kvh * static_cast<int>(p.n_chunks) + span;
    float* pa = part_acc +
                static_cast<uint64_t>(slot) * kQsaDecG * kQsaDecHd;
    int local_bad = any_bad | (cb_ptr != nullptr ? cb_ptr->bad : 0);
#pragma unroll
    for (int n = 0; n < kQsaDecHd / 16; ++n) {
        float v00 = acc[n][0];
        float v01 = acc[n][1];
        float v10 = acc[n][2];
        float v11 = acc[n][3];
        if (cb_ptr != nullptr) {
            v00 = fmaf(cb_ptr->acc[0][2 * lid][16 * n + gid], w1[0],
                       acc[n][0] * w0[0]);
            v01 = fmaf(cb_ptr->acc[0][2 * lid + 1][16 * n + gid], w1[1],
                       acc[n][1] * w0[1]);
            v10 = fmaf(cb_ptr->acc[0][2 * lid][16 * n + gid + 8], w1[0],
                       acc[n][2] * w0[0]);
            v11 = fmaf(cb_ptr->acc[0][2 * lid + 1][16 * n + gid + 8],
                       w1[1], acc[n][3] * w0[1]);
        }
        pa[(2 * lid) * kQsaDecHd + 16 * n + gid] = v00;
        pa[(2 * lid + 1) * kQsaDecHd + 16 * n + gid] = v01;
        pa[(2 * lid) * kQsaDecHd + 16 * n + gid + 8] = v10;
        pa[(2 * lid + 1) * kQsaDecHd + 16 * n + gid + 8] = v11;
        if (!isfinite(v00) || !isfinite(v01) || !isfinite(v10) ||
            !isfinite(v11)) {
            local_bad = 1;
        }
    }
    if (gid == 0) {
        part_m[slot * kQsaDecG + 2 * lid] = mc[0];
        part_m[slot * kQsaDecG + 2 * lid + 1] = mc[1];
        part_l[slot * kQsaDecG + 2 * lid] = l_run[0];
        part_l[slot * kQsaDecG + 2 * lid + 1] = l_run[1];
        if (isnan(mc[0]) || mc[0] == INFINITY || isnan(mc[1]) ||
            mc[1] == INFINITY || !isfinite(l_run[0]) ||
            !isfinite(l_run[1])) {
            local_bad = 1;
        }
    }
    local_bad = __any_sync(0xffffffffu, local_bad);
    if (lane == 0) {
        part_flag[slot] = local_bad ? 1 : 0;
    }
}

// Exact scalar replay of the reference int8 online-softmax semantics for one
// (token, head) pair: preserves duplicate entries, NaN -> mean V, +/-inf
// branches, and empty-selection -> zero output.
template <typename T>
__device__ __forceinline__ void qsa_dec_scalar_fallback(
    const QsaInt8DecodeParams& p, uint64_t token, int head, float* smem) {
    constexpr int NWarps = 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t width = p.selected_width;
    const uint64_t fb_seq = qsa_dec_seq_of_token(p, token);
    const uint64_t seq_len =
        fb_seq < p.num_seqs ? static_cast<uint64_t>(p.seq_lens[fb_seq]) : 0u;
    const int32_t* fb_block_row = p.block_table + fb_seq * p.max_blocks;
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(
                      __ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    const int kvh = head >> 3;
    const int hl = head & 7;
    (void)hl;
    const T* q = static_cast<const T*>(p.q) +
                 (token * 16u + static_cast<uint64_t>(head)) * kQsaDecHd;
    float qf[8];
    load_vec_as_float<T, 8>(q + lane * 8, qf);
    const int32_t* sel = p.selected_indices + token * p.selected_width;
    const uint64_t scale_off =
        static_cast<uint64_t>(kvh) * kQsaDecNsc * 2u;
    const int grp = lane >> 3;
    const uint64_t code_off = kQsaDecScaleBytes +
                              static_cast<uint64_t>(kvh) * kQsaDecHd +
                              lane * 8u;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float my_m = -INFINITY;
    float my_l = 0.0f;
    int my_nan = 0;
    for (uint64_t j = warp; j < width; j += NWarps) {
        const int32_t entry = sel[j];
        const uint32_t r =
            qsa_dec_resolve_row(p, fb_block_row, entry, seq_len, bs_pow2,
                                bs_shift);
        if (r == kQsaDecInvalidRow) {
            continue;
        }
        const uint8_t* base =
            p.k_cache + static_cast<uint64_t>(r) * kQsaDecTokenBytes;
        const float k_scale =
            f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(
                p.k_cache + static_cast<uint64_t>(r) * kQsaDecTokenBytes +
                scale_off + grp * 2u));
        const uint8_t* kptr =
            p.k_cache + static_cast<uint64_t>(r) * kQsaDecTokenBytes +
            code_off;
        (void)base;
        float kf[8];
        qsa_dec_unpack8(kptr, kf);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qf[i], kf[i], dot);
        }
        dot *= k_scale;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * p.softmax_scale;
        float alpha = 1.0f;
        float beta = -0.0f;
        if (isnan(score)) {
            my_nan = 1;
        } else if (score == INFINITY) {
            if (my_m != INFINITY) {
                my_m = INFINITY;
                my_l = 0.0f;
                alpha = 0.0f;
                beta = 1.0f;
            } else {
                alpha = 1.0f;
                beta = 1.0f;
            }
            my_l += 1.0f;
        } else if (score == -INFINITY) {
            if (my_m == -INFINITY) {
                my_l += 1.0f;
                alpha = 1.0f;
                beta = 1.0f;
            }
        } else if (my_m == INFINITY) {
        } else {
            const float new_m = fmaxf(my_m, score);
            alpha = (my_m == -INFINITY) ? 0.0f : __expf(my_m - new_m);
            beta = __expf(score - new_m);
            my_l = my_l * alpha + beta;
            my_m = new_m;
        }
        if ((__float_as_uint(beta) & 0x80000000u) == 0u) {
            const float v_scale =
                f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(
                    p.v_cache +
                    static_cast<uint64_t>(r) * kQsaDecTokenBytes +
                    scale_off + grp * 2u));
            const uint8_t* vptr =
                p.v_cache + static_cast<uint64_t>(r) * kQsaDecTokenBytes +
                code_off;
            float vf[8];
            qsa_dec_unpack8(vptr, vf);
            const float weighted = beta * v_scale;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(weighted, vf[i], acc[i] * alpha);
            }
        }
    }
    float* s_m = smem;
    float* s_l = s_m + NWarps;
    float* s_acc = s_l + NWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + NWarps * kQsaDecHd);
    if (lane == 0) {
        s_m[warp] = my_m;
        s_l[warp] = my_l;
        s_nan[warp] = my_nan;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp * kQsaDecHd + lane * 8 + i] = acc[i];
    }
    __syncthreads();
    int any_nan = 0;
#pragma unroll
    for (int w = 0; w < NWarps; ++w) {
        any_nan |= s_nan[w];
    }
    T* out = static_cast<T*>(p.out) +
             (token * 16u + static_cast<uint64_t>(head)) * kQsaDecHd;
    if (any_nan != 0) {
        float vacc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint64_t count = 0;
        for (uint64_t j = warp; j < width; j += NWarps) {
            const int32_t entry = sel[j];
            const uint32_t r =
                qsa_dec_resolve_row(p, fb_block_row, entry, seq_len, bs_pow2,
                                bs_shift);
            if (r == kQsaDecInvalidRow) {
                continue;
            }
            const float v_scale =
                f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(
                    p.v_cache +
                    static_cast<uint64_t>(r) * kQsaDecTokenBytes +
                    scale_off + grp * 2u));
            const uint8_t* vptr =
                p.v_cache + static_cast<uint64_t>(r) * kQsaDecTokenBytes +
                code_off;
            float vf[8];
            qsa_dec_unpack8(vptr, vf);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vacc[i] += vf[i] * v_scale;
            }
            ++count;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_acc[warp * kQsaDecHd + lane * 8 + i] = vacc[i];
        }
        if (lane == 0) {
            s_l[warp] = static_cast<float>(count);
        }
        __syncthreads();
        if (warp == 0) {
            float denom = 0.0f;
#pragma unroll
            for (int w = 0; w < NWarps; ++w) {
                denom += s_l[w];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane * 8 + i;
                float numer = 0.0f;
#pragma unroll
                for (int w = 0; w < NWarps; ++w) {
                    numer += s_acc[w * kQsaDecHd + d];
                }
                const float value = denom > 0.0f ? numer / denom : 0.0f;
                store_float(out + d, value);
            }
        }
        return;
    }
    if (warp == 0) {
        float max_m = -INFINITY;
#pragma unroll
        for (int w = 0; w < NWarps; ++w) {
            max_m = fmaxf(max_m, s_m[w]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            float denom = 0.0f;
            float numer = 0.0f;
#pragma unroll
            for (int w = 0; w < NWarps; ++w) {
                const float mw = s_m[w];
                float scale = 0.0f;
                if (max_m == -INFINITY) {
                    scale = 1.0f;
                } else if (max_m == INFINITY) {
                    scale = (mw == INFINITY) ? 1.0f : 0.0f;
                } else if (mw != -INFINITY) {
                    scale = __expf(mw - max_m);
                }
                denom += s_l[w] * scale;
                numer += s_acc[w * kQsaDecHd + d] * scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + d, value);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(256) qsa_int8_decode_merge_kernel(
    QsaInt8DecodeParams p) {
    constexpr int kWarps = 8;
    const uint64_t pair = blockIdx.x;
    const uint64_t token = pair / 16u;
    const int head = static_cast<int>(pair % 16u);
    if (token >= p.num_tokens) {
        return;
    }
    const int tid = threadIdx.x;
    const int kvh = head >> 3;
    const int hl = head & 7;
    const uint64_t nc = p.n_chunks;
    const float* row_base = p.scratch + token * p.scratch_stride;
    const float* acc_base = row_base;
    const float* m_base = acc_base + nc * kQsaDecNkv * kQsaDecG * kQsaDecHd;
    const float* l_base = m_base + nc * kQsaDecNkv * kQsaDecG;
    const int32_t* flag_base =
        reinterpret_cast<const int32_t*>(l_base + nc * kQsaDecNkv * kQsaDecG);
    int bad = 0;
    for (uint64_t c = 0; c < nc; ++c) {
        const uint64_t slot = static_cast<uint64_t>(kvh) * nc + c;
        if (flag_base[slot] != 0) {
            bad = 1;
        }
    }
    extern __shared__ __align__(16) float smem_float[];
    if (bad != 0) {
        qsa_dec_scalar_fallback<T>(p, token, head, smem_float);
        return;
    }
    float max_m = -INFINITY;
    for (uint64_t c = 0; c < nc; ++c) {
        const uint64_t slot = static_cast<uint64_t>(kvh) * nc + c;
        const float l = l_base[slot * kQsaDecG + hl];
        if (l > 0.0f) {
            max_m = fmaxf(max_m, m_base[slot * kQsaDecG + hl]);
        }
    }
    float denom = 0.0f;
    float numer = 0.0f;
    for (uint64_t c = 0; c < nc; ++c) {
        const uint64_t slot = static_cast<uint64_t>(kvh) * nc + c;
        const float l = l_base[slot * kQsaDecG + hl];
        const float m = m_base[slot * kQsaDecG + hl];
        const float w = (l > 0.0f) ? qsa_dec_ex2(m - max_m) : 0.0f;
        denom = fmaf(l, w, denom);
        numer = fmaf(acc_base[slot * kQsaDecG * kQsaDecHd + hl * kQsaDecHd +
                              tid],
                     w, numer);
    }
    const float value = denom > 0.0f ? numer / denom : 0.0f;
    const int nonfinite = !isfinite(value);
    if (__syncthreads_or(nonfinite)) {
        qsa_dec_scalar_fallback<T>(p, token, head, smem_float);
        return;
    }
    T* out = static_cast<T*>(p.out) +
             (token * 16u + static_cast<uint64_t>(head)) * kQsaDecHd;
    store_float(out + tid, value);
    (void)kWarps;
}

struct QsaInt8DecodeFastConfig {
    bool eligible = false;
    uint64_t n_chunks = 0;
    uint64_t scratch_floats = 0;
};

inline QsaInt8DecodeFastConfig qsa_int8_decode_config(
    uint32_t dtype, uint64_t num_tokens, uint64_t num_seqs,
    uint64_t num_q_heads, uint64_t num_kv_heads, uint64_t head_dim,
    uint64_t block_size, uint64_t selected_width, uint64_t max_blocks,
    const void* q, const void* k_cache, const void* v_cache, const void* out) {
    QsaInt8DecodeFastConfig cfg{};
    if ((dtype != KESTREL_DTYPE_F16 && dtype != KESTREL_DTYPE_BF16) ||
        num_seqs == 0 || num_seqs > num_tokens || num_q_heads != 16 ||
        num_kv_heads != 2 ||
        head_dim != kQsaDecHd || block_size == 0 || num_tokens == 0 ||
        num_tokens > 16 || selected_width == 0 ||
        selected_width > 0x3FFFFFFFull || max_blocks == 0 ||
        max_blocks > std::numeric_limits<uint64_t>::max() / block_size) {
        return cfg;
    }
    const uint64_t max_kv = max_blocks * block_size;
    if (max_kv == 0 || max_kv > 0xFFFFFFFEull) {
        return cfg;
    }
    const uintptr_t bits = reinterpret_cast<uintptr_t>(q) |
                           reinterpret_cast<uintptr_t>(k_cache) |
                           reinterpret_cast<uintptr_t>(v_cache) |
                           reinterpret_cast<uintptr_t>(out);
    if ((bits & 15u) != 0) {
        return cfg;
    }
    cfg.n_chunks = (selected_width + kQsaDecVspan - 1) / kQsaDecVspan;
    uint64_t acc = 0;
    if (cfg.n_chunks >
        std::numeric_limits<uint64_t>::max() /
            (static_cast<uint64_t>(kQsaDecNkv) * kQsaDecG * kQsaDecHd)) {
        return cfg;
    }
    const uint64_t ml = cfg.n_chunks * kQsaDecNkv * kQsaDecG;
    acc = cfg.n_chunks * kQsaDecNkv * kQsaDecG * kQsaDecHd;
    const uint64_t flags = cfg.n_chunks * kQsaDecNkv;
    if (acc > std::numeric_limits<uint64_t>::max() - 2 * ml - flags) {
        return cfg;
    }
    uint64_t stride = acc + 2 * ml + flags;
    stride = (stride + 3u) & ~static_cast<uint64_t>(3u);
    if (num_tokens > std::numeric_limits<uint64_t>::max() / stride) {
        return cfg;
    }
    cfg.scratch_floats = num_tokens * stride;
    cfg.eligible = true;
    return cfg;
}

template <typename T, int NW, int STG, int VT>
KestrelStatus qsa_int8_decode_launch_impl(QsaInt8DecodeParams p,
                                          size_t max_shared,
                                          cudaStream_t stream) {
    constexpr size_t verify_shared = sizeof(QsaDecSmem<STG, VT>);
    constexpr size_t merge_shared =
        (8u * kQsaDecHd + 16u + 8u) * sizeof(float);
    static thread_local DynamicSharedKernelCache verify_cache{};
    static thread_local DynamicSharedKernelCache merge_cache{};
    KestrelStatus status = ensure_kernel_dynamic_shared(
        reinterpret_cast<const void*>(
            qsa_int8_decode_verify_kernel<T, NW, STG, VT>),
        verify_shared, max_shared, &verify_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    status = ensure_kernel_dynamic_shared(
        reinterpret_cast<const void*>(qsa_int8_decode_merge_kernel<T>),
        merge_shared, max_shared, &merge_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    const dim3 grid(static_cast<unsigned>(p.n_chunks), kQsaDecNkv,
                    static_cast<unsigned>(p.num_tokens));
    qsa_int8_decode_verify_kernel<T, NW, STG, VT>
        <<<grid, 32 * NW, verify_shared, stream>>>(p);
    const unsigned merge_blocks =
        static_cast<unsigned>(p.num_tokens * 16u);
    qsa_int8_decode_merge_kernel<T>
        <<<merge_blocks, 256, merge_shared, stream>>>(p);
    return check_kernel_launch();
}

inline KestrelStatus launch_qsa_int8_decode_fast(
    const void* q, const uint8_t* k_cache, const uint8_t* v_cache, void* out,
    const int32_t* block_table, const uint32_t* seq_lens,
    const uint32_t* query_lens, const int32_t* selected_indices,
    uint32_t dtype, uint64_t num_tokens,
    uint64_t num_seqs, uint64_t max_blocks, uint64_t num_q_heads,
    uint64_t num_kv_heads, uint64_t head_dim, uint64_t block_size,
    uint64_t selected_width, float softmax_scale,
    const KvInt8LayoutInfo& layout, float* scratch, size_t scratch_floats,
    cudaStream_t stream) {
    const QsaInt8DecodeFastConfig cfg = qsa_int8_decode_config(
        dtype, num_tokens, num_seqs, num_q_heads, num_kv_heads, head_dim,
        block_size, selected_width, max_blocks, q, k_cache, v_cache, out);
    if (!cfg.eligible || layout.groups_per_head != kQsaDecNsc ||
        layout.scale_bytes != kQsaDecScaleBytes ||
        layout.token_bytes != kQsaDecTokenBytes || scratch == nullptr ||
        cfg.scratch_floats > scratch_floats) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    QsaInt8DecodeParams p{};
    p.q = q;
    p.k_cache = k_cache;
    p.v_cache = v_cache;
    p.out = out;
    p.block_table = block_table;
    p.seq_lens = seq_lens;
    p.query_lens = query_lens;
    p.selected_indices = selected_indices;
    p.scratch = scratch;
    p.num_tokens = num_tokens;
    p.num_seqs = num_seqs;
    p.max_blocks = max_blocks;
    p.block_size = block_size;
    p.selected_width = selected_width;
    p.n_chunks = cfg.n_chunks;
    p.scratch_stride = cfg.scratch_floats / num_tokens;
    p.softmax_scale = softmax_scale;
#ifndef KQSA_DEC_NW
#define KQSA_DEC_NW 2
#endif
#ifndef KQSA_DEC_STG
#define KQSA_DEC_STG 1
#endif
#ifndef KQSA_DEC_VT
#define KQSA_DEC_VT 16
#endif
    constexpr int VNW = KQSA_DEC_NW;
    constexpr int VSTG = KQSA_DEC_STG;
    constexpr int VVT = KQSA_DEC_VT;
    switch (dtype) {
        case KESTREL_DTYPE_F16:
            return qsa_int8_decode_launch_impl<__half, VNW, VSTG, VVT>(
                p, max_shared, stream);
        case KESTREL_DTYPE_BF16:
            return qsa_int8_decode_launch_impl<__nv_bfloat16, VNW, VSTG, VVT>(
                p, max_shared, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

}  // namespace