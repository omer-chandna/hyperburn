#pragma once

// Compressed per-token KV cache formats (fp16, kv8, k8v4) and the raw indexer key ring for qwen4exp
// (design §4.7).
//
// Formats (tunable `kv_mode`):
//   0 = fp16 : K and V stored as fp16 [max_seq][kHkv][kHd] (unchanged bits; keeps pinned hashes).
//   1 = kv8  : K and V stored as symmetric int8 [max_seq][kHkv][kHd] with one fp16 scale per
//              (token, head) in [max_seq][kHkv].
//   2 = k8v4 : K as in kv8; V as asymmetric uint4 (0..15) per group of 32 dims: 8 packed nibbles
//              per uint32_t in [max_seq][kHkv][kHd / 8] and __half2(scale, min) per group in
//              [max_seq][kHkv][kHd / 32].
//
// Quantization is strictly per token, so prefill chunking and pass width never alter any stored entry.
//
// Raw indexer keys live in a small fixed ring of `kIdxRawRing` (32) entries per attention layer
// instead of `[max_seq]`, freeing 256 B/layer/token in every mode. 32 entries hold the 0..3 open-block
// committed keys plus up to kMaxCols (16) columns of a speculative round or draft chain without
// clobbering the open block; snapshots save up to 3 open-block raw keys per attention layer.

#include "qwen4exp_ops.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace q4x {
namespace {

enum KvMode : int {
    kKvFp16 = 0,
    kKv8 = 1,
    kKvK8V4 = 2,
};

constexpr int kIdxRawRing = 32;  // power of 2; >= (kIdxPool - 1) + kMaxCols (19)
constexpr int kIdxRawMask = kIdxRawRing - 1;
constexpr int kIdxSnapKeys = kIdxPool - 1;  // up to 3 raw keys of an open pooled block
constexpr int kV4Group = 32;
constexpr int kV4GroupsPerHead = kHd / kV4Group;  // 8
constexpr int kV4WordsPerHead = kHd / 8;          // 32

// ---- RAM-tiered KV block cache constants & packed per-block layout (design §4.8)
//
// Each KV block holds kIdxPool (4) consecutive tokens packed contiguously (16-byte aligned) so a
// single cudaMemcpyAsync moves one block between VRAM and pinned RAM:
//   fp16 : kc[4*2*256] (4096 B) | vc[4*2*256] (4096 B)                            = 8192 B
//   kv8  : kq[4*2*256] (2048 B) | vq[4*2*256] (2048 B) | ks[8] (16) | vs[8] (16)  = 4128 B
//   k8v4 : kq[4*2*256] (2048 B) | vq4[4*2*32] (1024 B) | vs4[4*2*8] (256) | ks[8] = 3344 B
constexpr int kKvDenseBlocks = kIdxTopBlocks + 1;   // 513 blocks = tokens 0..2051 pinned in VRAM
constexpr int kKvMinDynBlocks = kIdxTopBlocks + 1;  // 513 dynamic slots (512 selected + 1 tail)
constexpr int kKvMinSlots = kKvDenseBlocks + kKvMinDynBlocks;  // 1026 minimum slots per layer

constexpr size_t kKvFp16BlockBytes = static_cast<size_t>(kIdxPool) * kHkv * kHd * sizeof(__half) * 2;
constexpr size_t kKv8BlockBytes = static_cast<size_t>(kIdxPool) * kHkv * kHd * 2 +
                                  static_cast<size_t>(kIdxPool) * kHkv * sizeof(__half) * 2;
constexpr size_t kKvK8V4BlockBytes = static_cast<size_t>(kIdxPool) * kHkv * kHd +
                                     static_cast<size_t>(kIdxPool) * kHkv * kV4WordsPerHead * sizeof(uint32_t) +
                                     static_cast<size_t>(kIdxPool) * kHkv * kV4GroupsPerHead * sizeof(__half2) +
                                     static_cast<size_t>(kIdxPool) * kHkv * sizeof(__half);

static_assert(kKvFp16BlockBytes == 8192 && (kKvFp16BlockBytes % 16) == 0);
static_assert(kKv8BlockBytes == 4128 && (kKv8BlockBytes % 16) == 0);
static_assert(kKvK8V4BlockBytes == 3344 && (kKvK8V4BlockBytes % 16) == 0);

__host__ __device__ constexpr size_t kv_block_bytes(int mode) {
    return mode == kKvFp16 ? kKvFp16BlockBytes : (mode == kKv8 ? kKv8BlockBytes : kKvK8V4BlockBytes);
}

// The arrays of a format, in the order they have in a packed block: bytes per position, and where the array begins in
// the block. `bytes` 0: the format has fewer.
struct KvField {
    size_t bytes, in_block;
};
constexpr int kKvMaxFields = 4;

constexpr KvField kv_field(int mode, int i) {
    constexpr size_t half = sizeof(__half);
    constexpr size_t vq4 = kHkv * kV4WordsPerHead * sizeof(uint32_t), vs4 = kHkv * kV4GroupsPerHead * 2 * half;
    constexpr size_t bytes[3][kKvMaxFields] = {
        {kHkv * kHd * half, kHkv * kHd * half, 0, 0},        // kc, vc
        {kHkv * kHd, kHkv * kHd, kHkv * half, kHkv * half},  // kq, vq, ks, vs
        {kHkv * kHd, vq4, vs4, kHkv * half},                 // kq, vq4, vs4, ks
    };
    size_t at = 0;
    for (int j = 0; j < i; ++j) at += bytes[mode][j] * kIdxPool;
    return {bytes[mode][i], at};
}

constexpr size_t kv_position_bytes(int mode) {
    size_t n = 0;
    for (int i = 0; i < kKvMaxFields; ++i) n += kv_field(mode, i).bytes;
    return n;
}

static_assert(kv_position_bytes(kKvFp16) * kIdxPool == kKvFp16BlockBytes);
static_assert(kv_position_bytes(kKv8) * kIdxPool == kKv8BlockBytes);
static_assert(kv_position_bytes(kKvK8V4) * kIdxPool == kKvK8V4BlockBytes);

struct KvView {
    const __half* kc = nullptr;
    const __half* vc = nullptr;
    const int8_t* kq = nullptr;
    const __half* ks = nullptr;
    const int8_t* vq = nullptr;
    const __half* vs = nullptr;
    const uint32_t* vq4 = nullptr;
    const __half2* vs4 = nullptr;
};

struct KvMut {
    __half* kc = nullptr;
    __half* vc = nullptr;
    int8_t* kq = nullptr;
    __half* ks = nullptr;
    int8_t* vq = nullptr;
    __half* vs = nullptr;
    uint32_t* vq4 = nullptr;
    __half2* vs4 = nullptr;
};

template <int MODE>
__device__ __forceinline__ KvMut kv_slot_mut(uint8_t* blocks, int slot) {
    uint8_t* p = blocks + static_cast<size_t>(slot) * kv_block_bytes(MODE);
    KvMut kv{};
    if constexpr (MODE == kKvFp16) {
        kv.kc = reinterpret_cast<__half*>(p);
        kv.vc = reinterpret_cast<__half*>(p + static_cast<size_t>(kIdxPool) * kHkv * kHd * sizeof(__half));
    } else if constexpr (MODE == kKv8) {
        constexpr size_t kq_b = static_cast<size_t>(kIdxPool) * kHkv * kHd;
        constexpr size_t ks_b = static_cast<size_t>(kIdxPool) * kHkv * sizeof(__half);
        kv.kq = reinterpret_cast<int8_t*>(p);
        kv.vq = reinterpret_cast<int8_t*>(p + kq_b);
        kv.ks = reinterpret_cast<__half*>(p + 2 * kq_b);
        kv.vs = reinterpret_cast<__half*>(p + 2 * kq_b + ks_b);
    } else {
        constexpr size_t kq_b = static_cast<size_t>(kIdxPool) * kHkv * kHd;
        constexpr size_t vq4_b = static_cast<size_t>(kIdxPool) * kHkv * kV4WordsPerHead * sizeof(uint32_t);
        constexpr size_t vs4_b = static_cast<size_t>(kIdxPool) * kHkv * kV4GroupsPerHead * sizeof(__half2);
        kv.kq = reinterpret_cast<int8_t*>(p);
        kv.vq4 = reinterpret_cast<uint32_t*>(p + kq_b);
        kv.vs4 = reinterpret_cast<__half2*>(p + kq_b + vq4_b);
        kv.ks = reinterpret_cast<__half*>(p + kq_b + vq4_b + vs4_b);
    }
    return kv;
}

template <int MODE>
__device__ __forceinline__ KvView kv_slot_view(const uint8_t* blocks, int slot) {
    const uint8_t* p = blocks + static_cast<size_t>(slot) * kv_block_bytes(MODE);
    KvView kv{};
    if constexpr (MODE == kKvFp16) {
        kv.kc = reinterpret_cast<const __half*>(p);
        kv.vc = reinterpret_cast<const __half*>(p + static_cast<size_t>(kIdxPool) * kHkv * kHd * sizeof(__half));
    } else if constexpr (MODE == kKv8) {
        constexpr size_t kq_b = static_cast<size_t>(kIdxPool) * kHkv * kHd;
        constexpr size_t ks_b = static_cast<size_t>(kIdxPool) * kHkv * sizeof(__half);
        kv.kq = reinterpret_cast<const int8_t*>(p);
        kv.vq = reinterpret_cast<const int8_t*>(p + kq_b);
        kv.ks = reinterpret_cast<const __half*>(p + 2 * kq_b);
        kv.vs = reinterpret_cast<const __half*>(p + 2 * kq_b + ks_b);
    } else {
        constexpr size_t kq_b = static_cast<size_t>(kIdxPool) * kHkv * kHd;
        constexpr size_t vq4_b = static_cast<size_t>(kIdxPool) * kHkv * kV4WordsPerHead * sizeof(uint32_t);
        constexpr size_t vs4_b = static_cast<size_t>(kIdxPool) * kHkv * kV4GroupsPerHead * sizeof(__half2);
        kv.kq = reinterpret_cast<const int8_t*>(p);
        kv.vq4 = reinterpret_cast<const uint32_t*>(p + kq_b);
        kv.vs4 = reinterpret_cast<const __half2*>(p + kq_b + vq4_b);
        kv.ks = reinterpret_cast<const __half*>(p + kq_b + vq4_b + vs4_b);
    }
    return kv;
}

__device__ __forceinline__ float kv_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float kv_warp_min(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void kv_half8(const uint4& raw, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(h[j]);
        f[2 * j] = v.x;
        f[2 * j + 1] = v.y;
    }
}

__device__ __forceinline__ void kv_i8_8(const uint2& raw, float scale, float* f) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        f[b] = __fmul_rn(static_cast<float>(static_cast<int8_t>((raw.x >> (8 * b)) & 0xffu)), scale);
        f[4 + b] = __fmul_rn(static_cast<float>(static_cast<int8_t>((raw.y >> (8 * b)) & 0xffu)), scale);
    }
}

// Store one token-head of K (lane holds vals[j] at dim lane + 32 * j) and V (vsrc[lane + 32 * j]).
template <int MODE>
__device__ __forceinline__ void kv_store_head(const KvMut& kv, int pos, int hh, const float kvals[8],
                                              const float* vsrc, int lane) {
    const size_t head_idx = static_cast<size_t>(pos) * kHkv + hh;
    const size_t off = head_idx * kHd;
    if constexpr (MODE == kKvFp16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kv.kc[off + lane + 32 * j] = __float2half(kvals[j]);
            kv.vc[off + lane + 32 * j] = __float2half(vsrc[lane + 32 * j]);
        }
    } else {
        // K8: symmetric int8 per (token, head) with fp16 scale.
        float kamax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) kamax = fmaxf(kamax, fabsf(kvals[j]));
        kamax = kv_warp_max(kamax);
        const __half khs = __float2half(fminf(kamax * (1.0f / 127.0f), 65504.0f));
        const float ks = __half2float(khs);
        if (lane == 0) kv.ks[head_idx] = khs;
        const float kinv = ks > 0.f ? __fdiv_rn(1.0f, ks) : 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = max(-127, min(127, __float2int_rn(kvals[j] * kinv)));
            kv.kq[off + lane + 32 * j] = static_cast<int8_t>(q);
        }

        if constexpr (MODE == kKv8) {
            float vvals[8];
            float vamax = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vvals[j] = vsrc[lane + 32 * j];
                vamax = fmaxf(vamax, fabsf(vvals[j]));
            }
            vamax = kv_warp_max(vamax);
            const __half vhs = __float2half(fminf(vamax * (1.0f / 127.0f), 65504.0f));
            const float vs = __half2float(vhs);
            if (lane == 0) kv.vs[head_idx] = vhs;
            const float vinv = vs > 0.f ? __fdiv_rn(1.0f, vs) : 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = max(-127, min(127, __float2int_rn(vvals[j] * vinv)));
                kv.vq[off + lane + 32 * j] = static_cast<int8_t>(q);
            }
        } else {
            // V4: asymmetric uint4 (0..15) per group of 32 dims; warp lanes 0..31 ARE group j.
            uint32_t* vq_dst = kv.vq4 + head_idx * kV4WordsPerHead;
            __half2* vs_dst = kv.vs4 + head_idx * kV4GroupsPerHead;
#pragma unroll
            for (int j = 0; j < kV4GroupsPerHead; ++j) {
                const float v = vsrc[lane + 32 * j];
                const float vmin = kv_warp_min(v);
                const float vmax = kv_warp_max(v);
                // Clamp min and scale to finite fp16 so large finite V never produces 0 * inf = NaN.
                const float vmin_c = fmaxf(-65504.0f, fminf(65504.0f, vmin));
                const float vscale = fminf(fmaxf(0.0f, vmax - vmin_c) * (1.0f / 15.0f), 65504.0f);
                const __half2 hsm = __floats2half2_rn(vscale, vmin_c);
                const float2 sm = __half22float2(hsm);
                if (lane == 0) vs_dst[j] = hsm;
                const int q =
                    sm.x > 0.f ? max(0, min(15, __float2int_rn(__fdiv_rn(v - sm.y, sm.x)))) : 0;
                uint32_t nib = static_cast<uint32_t>(q) << ((lane & 7) * 4);
                nib |= __shfl_xor_sync(0xffffffffu, nib, 1);
                nib |= __shfl_xor_sync(0xffffffffu, nib, 2);
                nib |= __shfl_xor_sync(0xffffffffu, nib, 4);
                if ((lane & 7) == 0) vq_dst[j * 4 + (lane >> 3)] = nib;
            }
        }
    }
}

// Load 8 contiguous dims [lane * 8 .. lane * 8 + 7] of K for token t, KV head g.
template <int MODE>
__device__ __forceinline__ void kv_load_k8(const KvView& kv, int t, int g, int lane, float kf[8]) {
    const size_t head_idx = static_cast<size_t>(t) * kHkv + g;
    if constexpr (MODE == kKvFp16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(kv.kc + head_idx * kHd + lane * 8);
        kv_half8(raw, kf);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(kv.kq + head_idx * kHd + lane * 8);
        const float s = __half2float(kv.ks[head_idx]);
        kv_i8_8(raw, s, kf);
    }
}

// Load 8 contiguous dims [lane * 8 .. lane * 8 + 7] of V for token t, KV head g.
template <int MODE>
__device__ __forceinline__ void kv_load_v8(const KvView& kv, int t, int g, int lane, float vf[8]) {
    const size_t head_idx = static_cast<size_t>(t) * kHkv + g;
    if constexpr (MODE == kKvFp16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(kv.vc + head_idx * kHd + lane * 8);
        kv_half8(raw, vf);
    } else if constexpr (MODE == kKv8) {
        const uint2 raw = *reinterpret_cast<const uint2*>(kv.vq + head_idx * kHd + lane * 8);
        const float s = __half2float(kv.vs[head_idx]);
        kv_i8_8(raw, s, vf);
    } else {
        const uint32_t nib = kv.vq4[head_idx * kV4WordsPerHead + lane];
        const float2 sm = __half22float2(kv.vs4[head_idx * kV4GroupsPerHead + (lane >> 2)]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vf[i] = __fmaf_rn(static_cast<float>((nib >> (4 * i)) & 0xfu), sm.x, sm.y);
        }
    }
}

// Prefetched raw value slice for k_attn_columns (matches fp16 register footprint & load schedule).
template <int MODE>
struct KvValPrefetch;

template <>
struct KvValPrefetch<kKvFp16> {
    uint4 raw;
    __device__ __forceinline__ void load(const KvView& kv, int t, int g, int lane) {
        raw = *reinterpret_cast<const uint4*>(kv.vc + (static_cast<size_t>(t) * kHkv + g) * kHd + lane * 8);
    }
    __device__ __forceinline__ void decode(float vf[8]) const { kv_half8(raw, vf); }
};

template <>
struct KvValPrefetch<kKv8> {
    uint2 raw;
    float s;
    __device__ __forceinline__ void load(const KvView& kv, int t, int g, int lane) {
        const size_t head_idx = static_cast<size_t>(t) * kHkv + g;
        raw = *reinterpret_cast<const uint2*>(kv.vq + head_idx * kHd + lane * 8);
        s = __half2float(kv.vs[head_idx]);
    }
    __device__ __forceinline__ void decode(float vf[8]) const { kv_i8_8(raw, s, vf); }
};

template <>
struct KvValPrefetch<kKvK8V4> {
    uint32_t nib;
    float2 sm;
    __device__ __forceinline__ void load(const KvView& kv, int t, int g, int lane) {
        const size_t head_idx = static_cast<size_t>(t) * kHkv + g;
        nib = kv.vq4[head_idx * kV4WordsPerHead + lane];
        sm = __half22float2(kv.vs4[head_idx * kV4GroupsPerHead + (lane >> 2)]);
    }
    __device__ __forceinline__ void decode(float vf[8]) const {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vf[i] = __fmaf_rn(static_cast<float>((nib >> (4 * i)) & 0xfu), sm.x, sm.y);
        }
    }
};

// ---- Templated attention prep / keys / dense attention kernels (fp16 keeps exact old arithmetic)

template <int MODE>
__device__ __forceinline__ void attn_prep_head_kv(int head, int c, const float* qg, const float* kin, const float* vin,
                                                  const float* qw, const float* kw, float* qout, KvMut kv, int rope_pos,
                                                  int kv_pos, float eps, float theta_scale) {
    const int lane = threadIdx.x & 31;
    const bool isk = head >= kHq;
    const int hh = isk ? head - kHq : head;
    const float* src = isk ? kin + static_cast<size_t>(c) * kHkv * kHd + hh * kHd
                           : qg + static_cast<size_t>(c) * kHq * 2 * kHd + hh * 2 * kHd;
    const float* w = isk ? kw : qw;
    float vals[8];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        vals[j] = src[lane + 32 * j];
        ss = __fmaf_rn(vals[j], vals[j], ss);
    }
    ss = akd::qg_warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(kHd) + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] = __fmul_rn(__fmul_rn(inv, vals[j]), w[lane + 32 * j]);
    static_assert(kNRot == 64, "lane i rotates the pair (i, i + 32) in vals[0], vals[1]");
    const float theta = __fmul_rn(static_cast<float>(rope_pos), powf(theta_scale, static_cast<float>(lane)));
    const float cs = cosf(theta), sn = sinf(theta);
    const float x0 = vals[0], x1 = vals[1];
    vals[0] = __fsub_rn(__fmul_rn(x0, cs), __fmul_rn(x1, sn));
    vals[1] = __fmaf_rn(x0, sn, __fmul_rn(cs, x1));
    if (!isk) {
        float* dst = qout + (static_cast<size_t>(c) * kHq + hh) * kHd;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[lane + 32 * j] = vals[j];
    } else {
        const float* vsrc = vin + static_cast<size_t>(c) * kHkv * kHd + hh * kHd;
        kv_store_head<MODE>(kv, kv_pos, hh, vals, vsrc, lane);
    }
}

// grid ((Hq + Hkv + 7) / 8, T), 256 threads.
template <int MODE>
__global__ void __launch_bounds__(256) k_attn_prep_kv(const float* qg, const float* kin, const float* vin,
                                                      const float* qw, const float* kw, float* qout, KvMut kv, int pos0,
                                                      float eps, float theta_scale) {
    const int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (head >= kHq + kHkv) return;
    const int pos = pos0 + blockIdx.y;
    attn_prep_head_kv<MODE>(head, blockIdx.y, qg, kin, vin, qw, kw, qout, kv, pos, pos, eps, theta_scale);
}

// Key/value heads alone (used by mtp_fill). grid T, 32 * Hkv threads.
template <int MODE>
__global__ void __launch_bounds__(32 * kHkv) k_attn_keys_kv(const float* kin, const float* vin, const float* kw,
                                                            KvMut kv, int pos0, float eps, float theta_scale) {
    const int pos = pos0 + blockIdx.x;
    attn_prep_head_kv<MODE>(kHq + (threadIdx.x >> 5), blockIdx.x, nullptr, kin, vin, nullptr, kw, nullptr, kv, pos, pos,
                            eps, theta_scale);
}

// Tiered versions: write each token into its packed VRAM block slot (write_slots[(pos >> 2) - b0], sub = pos & 3).
template <int MODE>
__global__ void __launch_bounds__(256) k_attn_prep_tiered(const float* qg, const float* kin, const float* vin,
                                                          const float* qw, const float* kw, float* qout,
                                                          uint8_t* blocks, const int* write_slots, int b0, int pos0,
                                                          float eps, float theta_scale) {
    const int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (head >= kHq + kHkv) return;
    const int pos = pos0 + blockIdx.y;
    KvMut kv{};
    if (head >= kHq) kv = kv_slot_mut<MODE>(blocks, write_slots[(pos >> 2) - b0]);
    attn_prep_head_kv<MODE>(head, blockIdx.y, qg, kin, vin, qw, kw, qout, kv, pos, pos & (kIdxPool - 1), eps,
                            theta_scale);
}

template <int MODE>
__global__ void __launch_bounds__(32 * kHkv) k_attn_keys_tiered(const float* kin, const float* vin, const float* kw,
                                                                uint8_t* blocks, const int* write_slots, int b0,
                                                                int pos0, float eps, float theta_scale) {
    const int pos = pos0 + blockIdx.x;
    const KvMut kv = kv_slot_mut<MODE>(blocks, write_slots[(pos >> 2) - b0]);
    attn_prep_head_kv<MODE>(kHq + (threadIdx.x >> 5), blockIdx.x, nullptr, kin, vin, nullptr, kw, nullptr, kv, pos,
                            pos & (kIdxPool - 1), eps, theta_scale);
}

// Dense causal attention shared body (untiered or tiered dense prefix slots 0..kKvDenseBlocks-1).
template <int MODE, bool TIERED>
__device__ __forceinline__ void attn_dense_impl(const float* q, KvView kv, const uint8_t* blocks, const float* qg,
                                                float* y, int pos0) {
    __shared__ float sm_m[8][kAttnNr];
    __shared__ float sm_l[8][kAttnNr];
    __shared__ float sm_o[8][kAttnNr][kHd];
    const int h0 = blockIdx.x * kAttnNr;
    const int g = h0 / (kHq / kHkv);
    const int c = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int seq = pos0 + c + 1;
    float qr[kAttnNr][8], acc[kAttnNr][8], m[kAttnNr], l[kAttnNr];
#pragma unroll
    for (int r = 0; r < kAttnNr; ++r) {
        m[r] = -1.0e30f;
        l[r] = 0.f;
        const float* qh = q + (static_cast<size_t>(c) * kHq + h0 + r) * kHd + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qr[r][j] = qh[j] * 0.0625f;
            acc[r][j] = 0.f;
        }
    }
    for (int t = warp; t < seq; t += 8) {
        float kf[8], vf[8];
        if constexpr (TIERED) {
            const KvView bv = kv_slot_view<MODE>(blocks, t >> 2);
            const int sub = t & (kIdxPool - 1);
            kv_load_k8<MODE>(bv, sub, g, lane, kf);
            kv_load_v8<MODE>(bv, sub, g, lane, vf);
        } else {
            kv_load_k8<MODE>(kv, t, g, lane, kf);
            kv_load_v8<MODE>(kv, t, g, lane, vf);
        }
        float dots[kAttnNr];
#pragma unroll
        for (int r = 0; r < kAttnNr; ++r) {
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = __fmaf_rn(qr[r][j], kf[j], dot);
            dots[r] = dot;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int r = 0; r < kAttnNr; ++r) dots[r] += __shfl_xor_sync(0xffffffffu, dots[r], o);
        }
#pragma unroll
        for (int r = 0; r < kAttnNr; ++r) {
            const float mn = fmaxf(m[r], dots[r]);
            const float corr = g_exp(m[r] - mn);
            const float p = g_exp(dots[r] - mn);
            l[r] = __fmaf_rn(corr, l[r], p);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][j] = __fmaf_rn(corr, acc[r][j], __fmul_rn(p, vf[j]));
            m[r] = mn;
        }
    }
#pragma unroll
    for (int r = 0; r < kAttnNr; ++r) {
        if (lane == 0) {
            sm_m[warp][r] = m[r];
            sm_l[warp][r] = l[r];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_o[warp][r][lane * 8 + j] = acc[r][j];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < kAttnNr * kHd; idx += blockDim.x) {
        const int r = idx / kHd;
        const int dd = idx - r * kHd;
        float M = -1.0e30f;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, sm_m[w][r]);
        float L = 0.f, o = 0.f;
        for (int w = 0; w < 8; ++w) {
            const float e = sm_l[w][r] > 0.f ? g_exp(sm_m[w][r] - M) : 0.f;
            L = __fmaf_rn(sm_l[w][r], e, L);
            o = __fmaf_rn(sm_o[w][r][dd], e, o);
        }
        const int h = h0 + r;
        const float val = o / L;
        const float gate = qg[static_cast<size_t>(c) * kHq * 2 * kHd + h * 2 * kHd + kHd + dd];
        y[static_cast<size_t>(c) * kHq * kHd + h * kHd + dd] = __fmul_rn(g_sigmoid(gate), val);
    }
}

// Dense causal attention for all KV modes. grid (Hq / kAttnNr, T), 256 threads.
template <int MODE>
__global__ void __launch_bounds__(256) k_attn_kv(const float* q, KvView kv, const float* qg, float* y, int pos0) {
    attn_dense_impl<MODE, false>(q, kv, nullptr, qg, y, pos0);
}

template <int MODE>
__global__ void __launch_bounds__(256) k_attn_dense_tiered(const float* q, const uint8_t* blocks, const float* qg,
                                                           float* y, int pos0) {
    attn_dense_impl<MODE, true>(q, KvView{}, blocks, qg, y, pos0);
}

// ---- Raw indexer key ring (kIdxRawRing entries per attention layer)

// Pools completed 4-token blocks [b_start, b_start + n_blocks) using raw keys from the current pass's
// `kraw` for positions >= pos0 and from `ring` for positions < pos0 (the open block from before pos0).
// Bit-identical to k_idx_store_raw + k_idx_pool because kraw entries are rounded through fp16.
// grid ceil(n_blocks / 4), 128 threads.
__global__ void __launch_bounds__(128) k_idx_pool_ring(const float* kraw, const __half* ring, const float* k_norm,
                                                       __half* cache_pool, int pos0, int b_start, int n_blocks,
                                                       float eps, float theta_scale) {
    const int lane = threadIdx.x & 31;
    const int bi = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (bi >= n_blocks) return;
    const int b = b_start + bi;
    auto raw_at = [&](int p, int d) -> float {
        const __half h = p >= pos0 ? __float2half(kraw[static_cast<size_t>(p - pos0) * kIdxHd + d])
                                   : ring[static_cast<size_t>(p & kIdxRawMask) * kIdxHd + d];
        return __half2float(h);
    };
    float vals[4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        const int p0 = b * kIdxPool;
        const float k0 = raw_at(p0 + 0, d);
        const float k1 = raw_at(p0 + 1, d);
        const float k2 = raw_at(p0 + 2, d);
        const float k3 = raw_at(p0 + 3, d);
        const float pk = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(k0, k1), k2), k3), 0.25f);
        vals[j] = pk;
        ss = __fmaf_rn(pk, pk, ss);
    }
    ss = akd::qg_warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(kIdxHd) + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) vals[j] = __fmul_rn(__fmul_rn(inv, vals[j]), k_norm[lane + 32 * j]);
    const float theta = __fmul_rn(static_cast<float>(b * kIdxPool), powf(theta_scale, static_cast<float>(lane)));
    const float cs = cosf(theta), sn = sinf(theta);
    const float x0 = vals[0], x1 = vals[1];
    vals[0] = __fsub_rn(__fmul_rn(x0, cs), __fmul_rn(x1, sn));
    vals[1] = __fmaf_rn(x0, sn, __fmul_rn(cs, x1));
    __half* dst = cache_pool + static_cast<size_t>(b) * kIdxHd;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = __float2half(vals[j]);
}

// Stores the last min(T, kIdxRawRing) raw keys of [pos0, pos0 + T) into the ring.
// Run AFTER k_idx_pool_ring so earlier open-block entries in `ring` stay intact during pooling.
// grid ceil(keep * kIdxHd / 256), 256 threads.
__global__ void __launch_bounds__(256) k_idx_store_ring(const float* kraw, __half* ring, int pos0, int T) {
    const int keep = T < kIdxRawRing ? T : kIdxRawRing;
    const int c0 = T - keep;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(keep) * kIdxHd) return;
    const int c = c0 + static_cast<int>(i / kIdxHd);
    const int d = static_cast<int>(i % kIdxHd);
    ring[static_cast<size_t>((pos0 + c) & kIdxRawMask) * kIdxHd + d] =
        __float2half(kraw[static_cast<size_t>(c) * kIdxHd + d]);
}

// Saves the (abs_pos % 4) open-block raw keys before `abs_pos` into a snapshot slot (in pinned RAM).
// Used during wide passes while `kraw` holds [pos0, pos0 + T) and `ring` holds earlier keys.
// grid 1, 256 threads.
__global__ void __launch_bounds__(256) k_idx_save_from_pass(const float* kraw, const __half* ring, __half* dst,
                                                            int pos0, int abs_pos) {
    const int rem = abs_pos & (kIdxPool - 1);
    const int base = abs_pos - rem;
    for (int i = threadIdx.x; i < rem * kIdxHd; i += blockDim.x) {
        const int r = i / kIdxHd;
        const int d = i % kIdxHd;
        const int p = base + r;
        dst[i] = p >= pos0 ? __float2half(kraw[static_cast<size_t>(p - pos0) * kIdxHd + d])
                           : ring[static_cast<size_t>(p & kIdxRawMask) * kIdxHd + d];
    }
}

// Saves the (abs_pos % 4) open-block raw keys before `abs_pos` from `ring` into a snapshot slot.
// Used for snapshots between passes and during narrow passes (where ring holds all recent keys).
// grid 1, 256 threads.
__global__ void __launch_bounds__(256) k_idx_save_from_ring(const __half* ring, __half* dst, int abs_pos) {
    const int rem = abs_pos & (kIdxPool - 1);
    const int base = abs_pos - rem;
    for (int i = threadIdx.x; i < rem * kIdxHd; i += blockDim.x) {
        const int r = i / kIdxHd;
        const int d = i % kIdxHd;
        dst[i] = ring[static_cast<size_t>((base + r) & kIdxRawMask) * kIdxHd + d];
    }
}

static_assert(kv_block_bytes(kKvFp16) % 16 == 0 && kv_block_bytes(kKv8) % 16 == 0 &&
                  kv_block_bytes(kKvK8V4) % 16 == 0,
              "tiered KV blocks must be 16-byte aligned for uint4 scatter/gather");

// Copies gridDim.x contiguous blocks from `src` (device staging) into `blocks[slots[i]]`.
// block_u4 = kv_block_bytes(mode) / 16.
__global__ void __launch_bounds__(256) k_kv_scatter(const uint8_t* __restrict__ src, uint8_t* __restrict__ blocks,
                                                    const int* __restrict__ slots, int block_u4) {
    const int i = blockIdx.x;
    const size_t stride = static_cast<size_t>(block_u4);
    const uint4* s = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(i) * stride;
    uint4* d = reinterpret_cast<uint4*>(blocks) + static_cast<size_t>(slots[i]) * stride;
    for (int j = threadIdx.x; j < block_u4; j += blockDim.x) d[j] = s[j];
}

// Copies gridDim.x blocks from `blocks[slots[i]]` contiguously into `dst` (device staging).
// block_u4 = kv_block_bytes(mode) / 16.
__global__ void __launch_bounds__(256) k_kv_gather(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ dst,
                                                   const int* __restrict__ slots, int block_u4) {
    const int i = blockIdx.x;
    const size_t stride = static_cast<size_t>(block_u4);
    const uint4* s = reinterpret_cast<const uint4*>(blocks) + static_cast<size_t>(slots[i]) * stride;
    uint4* d = reinterpret_cast<uint4*>(dst) + static_cast<size_t>(i) * stride;
    for (int j = threadIdx.x; j < block_u4; j += blockDim.x) d[j] = s[j];
}

}  // namespace
}  // namespace q4x
