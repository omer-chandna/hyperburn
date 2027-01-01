// The qwen4exp ops between the matrix products (native/engines/qwen4exp/qwen4exp_ops.cuh) against the scalar CPU
// reference (native/core/ref/qwen4exp_ref.cpp) on random data. Two kinds of check:
//   - bitwise, for every op without a reduction (the embedding rows, the hyper-connection lo / pre / post, the GDN
//     conv, SwiGLU, the router, the expert sum) and for the q8_1 activations every op writes: the reference runs
//     with the approximate functions (expf, sigmoid, SiLU, 1 / x, softplus) taken from the GPU for the same
//     arguments (an oracle: the reference records the arguments, a probe kernel evaluates them with the kernels'
//     own device functions), so everything around them must match bit for bit;
//     The routed experts' activation needs no oracle: native/cpu/expert_act.cpp computes the same bits on the CPU;
//   - within a tolerance against libm, for the approximate functions themselves and for the ops built on a
//     reduction (the grouped RMSNorm, the GDN delta rule and gated norm, attention prep and attention); each line
//     prints the largest error found.
// The kernels that do the work of others (the grouped experts, qwen4exp_fused.cuh, and k_router_post and k_hand_finish
// in qwen4exp_hybrid.cuh) are compared with those, bitwise; so are the tiles of qgemm_ll.cuh with the GEMVs of
// qgemv.cuh.
// Exit code 1 on any failure. Build with --use_fast_math (the header refuses otherwise) and run from the repository
// root: see CONTRIBUTING.md ("Kernel bit-equality checks").
#include "qgemm_ll.cuh"
#include "qwen4exp_columns.cuh"
#include "qwen4exp_fused.cuh"
#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_kv.cuh"
#include "qwen4exp_lookahead.cuh"
#include "qwen4exp_mtp.cuh"
#include "qwen4exp_ops.cuh"
#include "qwen4exp_tc.cuh"
#include "sample.cuh"
#include "qwen4exp_ref.h"
#include "quant_ref.h"

#include "cpu/expert_kernels.h"
#include "hyperburn/cpu.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace R = akd::ref::q4x;
using R::Fn;

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

static long g_bad = 0;
static std::vector<float> g_rcp;  // rcp.approx of 1.m, for the reference q8_1 quantizer

template <typename T>
static T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static T* dev_n(size_t n) {
    T* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T) + 64));
    CK(cudaMemset(d, 0xff, n * sizeof(T) + 64));
    return d;
}

template <typename T>
static std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

template <typename T>
static void expect_bits(const std::string& what, const T* got, const T* want, size_t n) {
    long bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0) {
            if (bad < 4) {
                std::printf("  %s [%zu]: got %.9g, want %.9g\n", what.c_str(), i, static_cast<double>(got[i]),
                            static_cast<double>(want[i]));
            }
            ++bad;
        }
    }
    std::printf("%-52s %8zu values, bitwise: %ld mismatches\n", what.c_str(), n, bad);
    g_bad += bad;
}

// |got - want| <= rel * max(|want|, floor) for every value; prints the largest relative error (to the same scale).
static void expect_close(const std::string& what, const float* got, const float* want, size_t n, double rel,
                         double floor) {
    long bad = 0;
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const double scale = std::fmax(std::fabs(static_cast<double>(want[i])), floor);
        const double err = std::fabs(static_cast<double>(got[i]) - want[i]) / scale;
        if (!(err <= rel)) {
            if (bad < 4) std::printf("  %s [%zu]: got %.9g, want %.9g\n", what.c_str(), i, got[i], want[i]);
            ++bad;
        }
        if (err > worst || std::isnan(err)) worst = err;
    }
    std::printf("%-52s %8zu values, max rel err %.3g (tol %.0e): %ld failures\n", what.c_str(), n, worst, rel, bad);
    g_bad += bad;
}

// The q8_1 the GPU wrote for its own f32 values must be what the reference quantizer makes of them.
static void expect_q8(const std::string& what, const std::vector<float>& x, const std::vector<int8_t>& q,
                      const std::vector<float>& d) {
    std::vector<int8_t> rq(x.size());
    std::vector<float> rd(x.size() / 32);
    akd::ref::quantize_q8_1_ll(x.data(), rq.data(), rd.data(), static_cast<int>(x.size()), g_rcp.data());
    expect_bits(what + " q8_1 values", q.data(), rq.data(), x.size());
    expect_bits(what + " q8_1 scales", d.data(), rd.data(), rd.size());
}

static std::vector<float> randn(size_t n, std::mt19937& rng, float sd = 1.f, float mean = 0.f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

// ---- The oracle: the GPU's values of the approximate functions.

static __global__ void k_probe(int fn, const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    switch (static_cast<Fn>(fn)) {
        case Fn::Exp: y[i] = q4x::g_exp(x[i]); break;
        case Fn::Sigmoid: y[i] = q4x::g_sigmoid(x[i]); break;
        case Fn::Silu: y[i] = q4x::g_silu(x[i]); break;
        case Fn::Recip: y[i] = q4x::g_recip(x[i]); break;
        case Fn::Softplus: y[i] = q4x::g_softplus(x[i]); break;
        case Fn::Exp2: y[i] = exp2f(x[i]); break;
        case Fn::Log2: y[i] = log2f(x[i]); break;
        case Fn::Cos: y[i] = cosf(x[i]); break;
        case Fn::Sin: y[i] = sinf(x[i]); break;
    }
}

static std::vector<float> probe(Fn f, const std::vector<float>& x) {
    if (x.empty()) return {};
    float* dx = to_dev(x);
    float* dy = dev_n<float>(x.size());
    k_probe<<<static_cast<int>((x.size() + 255) / 256), 256>>>(static_cast<int>(f), dx, dy, static_cast<int>(x.size()));
    CK(cudaGetLastError());
    std::vector<float> y = to_host(dy, x.size());
    CK(cudaFree(dx));
    CK(cudaFree(dy));
    return y;
}

// Answers with the GPU's value for every argument it has seen; records the others (answering them with libm).
struct Oracle : R::Math {
    mutable std::map<std::pair<int, uint32_t>, float> vals;
    mutable std::vector<std::pair<int, uint32_t>> fresh;
    float operator()(Fn f, float x) const override {
        uint32_t b;
        std::memcpy(&b, &x, 4);
        const auto key = std::make_pair(static_cast<int>(f), b);
        auto it = vals.find(key);
        if (it != vals.end()) return it->second;
        fresh.push_back(key);
        return R::libm()(f, x);
    }
    // Evaluates the fresh arguments on the GPU.
    void fill() const {
        for (int f = 0; f <= static_cast<int>(Fn::Sin); ++f) {
            std::vector<float> xs;
            for (const auto& k : fresh) {
                if (k.first != f) continue;
                float x;
                std::memcpy(&x, &k.second, 4);
                xs.push_back(x);
            }
            const std::vector<float> ys = probe(static_cast<Fn>(f), xs);
            size_t i = 0;
            for (const auto& k : fresh) {
                if (k.first == f) vals[k] = ys[i++];
            }
        }
        fresh.clear();
    }
};

// Runs `ref(math)` until it asks for no argument the GPU has not answered (an argument can depend on earlier
// answers, as 1 / sum does on the exps), so the last run used the GPU's values throughout.
template <class F>
static void with_oracle(const std::string& what, F ref) {
    Oracle o;
    for (int round = 0; round < 8; ++round) {
        ref(static_cast<const R::Math&>(o));
        if (o.fresh.empty()) return;
        o.fill();
    }
    std::printf("  %s: the oracle did not settle\n", what.c_str());
    ++g_bad;
}

static __global__ void k_rcp_table(float* out) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= (1u << 23)) return;
    const float x = __uint_as_float(0x3f800000u | m);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    out[m] = r;
}

// ---- 1. The approximate functions against libm.

static void check_fns() {
    std::vector<float> x;
    for (int i = -3000; i <= 3000; ++i) x.push_back(i * 0.01f + 0.003f);
    const struct {
        Fn f;
        const char* name;
        double tol;
    } fns[] = {{Fn::Exp, "expf", 1e-5}, {Fn::Sigmoid, "sigmoid", 1e-5}, {Fn::Silu, "silu", 1e-5},
               {Fn::Recip, "1 / x", 1e-6}, {Fn::Softplus, "softplus", 1e-5}};
    for (const auto& f : fns) {
        std::vector<float> want(x.size());
        for (size_t i = 0; i < x.size(); ++i) want[i] = R::libm()(f.f, x[i]);
        const std::vector<float> got = probe(f.f, x);
        expect_close(std::string("fn ") + f.name + " on [-30, 30]", got.data(), want.data(), x.size(), f.tol, 1e-30);
    }
}

// rope.cu's powf(theta_scale, i) under fast-math is exp2f(i * log2f(theta_scale)); the reference relies on it.
static __global__ void k_pow_probe(float ts, float* a, float* b) {
    const int i = threadIdx.x;
    a[i] = powf(ts, static_cast<float>(i));
    b[i] = exp2f(static_cast<float>(i) * log2f(ts));
}

static void check_pow() {
    float *da = dev_n<float>(32), *db = dev_n<float>(32);
    k_pow_probe<<<1, 32>>>(std::pow(1e7f, -2.0f / 64.0f), da, db);
    CK(cudaGetLastError());
    const std::vector<float> a = to_host(da, 32), b = to_host(db, 32);
    expect_bits("powf(theta_scale, i) = exp2f(i log2f(theta_scale))", a.data(), b.data(), 32);
    CK(cudaFree(da));
    CK(cudaFree(db));
}

// ---- 2. Embedding rows (Q5_K or Q6_K, ggml's dequantize_row_q{5,6}_K) into the four streams.

template <int code>
static void check_embed(const std::string& type, std::mt19937& rng) {
    const int T = 3;
    const size_t rb = akd::qt_bytes(code, R::kD), bb = akd::qt_block_bytes(code);
    std::vector<uint8_t> rows(rb * T);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : rows) b = static_cast<uint8_t>(byte(rng));
    for (size_t blk = 0; blk < rows.size() / bb; ++blk) {  // finite fp16 d and dmin
        const __half d = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -10 - byte(rng) % 8));
        if (code == akd::kQtQ6_K) {  // has no dmin
            std::memcpy(&rows[blk * bb + 208], &d, 2);
            continue;
        }
        const __half dm = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -12 - byte(rng) % 8));
        std::memcpy(&rows[blk * bb], &d, 2);
        std::memcpy(&rows[blk * bb + 2], &dm, 2);
    }
    uint8_t* dr = to_dev(rows);
    float* dR = dev_n<float>(static_cast<size_t>(T) * R::kDH);
    q4x::k_embed<code><<<T, 256>>>(dr, rb, dR);
    CK(cudaGetLastError());
    const std::vector<float> got = to_host(dR, static_cast<size_t>(T) * R::kDH);
    std::vector<float> want(static_cast<size_t>(T) * R::kDH);
    for (int c = 0; c < T; ++c) {
        std::vector<float> row(R::kD);
        akd::ref::dequant_row(code, rows.data() + c * rb, row.data(), R::kD);
        for (int s = 0; s < R::kHc; ++s) std::copy(row.begin(), row.end(), want.begin() + c * R::kDH + s * R::kD);
    }
    expect_bits("embed " + type + " rows x 4 streams", got.data(), want.data(), got.size());
    CK(cudaFree(dr));
    CK(cudaFree(dR));
}

// ---- 3. Hyper-connections (§3.2, §3.3).

static void check_hc(std::mt19937& rng) {
    const int T = 3;
    const float eps = 1e-6f;
    // Grouped RMSNorm: streams of different scales.
    std::vector<float> Rm = randn(static_cast<size_t>(T) * R::kDH, rng);
    for (int c = 0; c < T; ++c) {
        for (int s = 0; s < R::kHc; ++s) {
            for (int i = 0; i < R::kD; ++i) Rm[c * R::kDH + s * R::kD + i] *= std::ldexp(1.f, 3 * s - 4 + c);
        }
    }
    const std::vector<float> gamma = randn(R::kDH, rng, 0.2f, 1.f);
    {
        float *dR = to_dev(Rm), *dg = to_dev(gamma), *dxn = dev_n<float>(Rm.size()), *dxd = dev_n<float>(Rm.size() / 32);
        int8_t* dxq = dev_n<int8_t>(Rm.size());
        q4x::k_hc_norm<<<dim3(R::kHc, T), 256>>>(dR, dg, dxn, dxq, dxd, eps);
        CK(cudaGetLastError());
        const std::vector<float> xn = to_host(dxn, Rm.size());
        std::vector<float> want(Rm.size());
        for (int c = 0; c < T; ++c) R::hc_norm(Rm.data() + c * R::kDH, gamma.data(), want.data() + c * R::kDH, eps);
        expect_close("hc_norm (grouped RMSNorm x gamma)", xn.data(), want.data(), xn.size(), 1e-5, 0);
        expect_q8("hc_norm", xn, to_host(dxq, Rm.size()), to_host(dxd, Rm.size() / 32));
        for (void* p : {static_cast<void*>(dR), static_cast<void*>(dg), static_cast<void*>(dxn),
                        static_cast<void*>(dxd), static_cast<void*>(dxq)}) {
            CK(cudaFree(p));
        }
    }
    // lo / inject from a [D -> 260] product (column stride 260).
    {
        const std::vector<float> y = randn(static_cast<size_t>(T) * R::kLow + T * R::kHc + 0, rng, 6.f);
        float* dy = to_dev(y);
        int8_t* dq = dev_n<int8_t>(T * R::kLow);
        float *dd = dev_n<float>(T * R::kLow / 32), *dinj = dev_n<float>(T * R::kHc);
        q4x::k_hc_lo<<<T, 256>>>(dy, R::kLow + R::kHc, dq, dd, dinj);
        CK(cudaGetLastError());
        std::vector<float> lo(T * R::kLow), inj(T * R::kHc);
        with_oracle("hc_lo", [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::hc_lo(y.data() + c * (R::kLow + R::kHc), lo.data() + c * R::kLow, inj.data() + c * R::kHc, m);
            }
        });
        std::vector<int8_t> rq(lo.size());
        std::vector<float> rd(lo.size() / 32);
        akd::ref::quantize_q8_1_ll(lo.data(), rq.data(), rd.data(), static_cast<int>(lo.size()), g_rcp.data());
        const std::vector<int8_t> gq = to_host(dq, lo.size());
        const std::vector<float> gd = to_host(dd, rd.size());
        const std::vector<float> ginj = to_host(dinj, inj.size());
        expect_bits("hc_lo silu(y / 4) q8_1 values", gq.data(), rq.data(), rq.size());
        expect_bits("hc_lo silu(y / 4) q8_1 scales", gd.data(), rd.data(), rd.size());
        expect_bits("hc_lo inject y / 4", ginj.data(), inj.data(), inj.size());
        CK(cudaFree(dy));
        CK(cudaFree(dq));
        CK(cudaFree(dd));
        CK(cudaFree(dinj));
    }
    // Sigmoid-gated stream mean, fused (trunk) and unfused (output head).
    for (int fused = 1; fused >= 0; --fused) {
        const std::vector<float> xn = randn(static_cast<size_t>(T) * R::kDH, rng);
        const std::vector<float> g = randn(static_cast<size_t>(T) * R::kDH, rng, 4.f);
        float *dxn = to_dev(xn), *dg = to_dev(g), *dcur = dev_n<float>(T * R::kD), *dcd = dev_n<float>(T * R::kD / 32);
        int8_t* dcq = dev_n<int8_t>(T * R::kD);
        if (fused) {
            q4x::k_hc_pre<true><<<dim3(R::kD / 256, T), 256>>>(dxn, dg, dcur, dcq, dcd);
        } else {
            q4x::k_hc_pre<false><<<dim3(R::kD / 256, T), 256>>>(dxn, dg, dcur, dcq, dcd);
        }
        CK(cudaGetLastError());
        const std::vector<float> cur = to_host(dcur, T * R::kD);
        std::vector<float> want(T * R::kD);
        const std::string name = fused ? "hc_pre fused (trunk)" : "hc_pre unfused (output head)";
        with_oracle(name, [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::hc_pre(xn.data() + c * R::kDH, g.data() + c * R::kDH, want.data() + c * R::kD, fused != 0, m);
            }
        });
        expect_bits(name, cur.data(), want.data(), cur.size());
        expect_q8(name, cur, to_host(dcq, cur.size()), to_host(dcd, cur.size() / 32));
        std::vector<float> lm(T * R::kD);
        for (int c = 0; c < T; ++c) {
            R::hc_pre(xn.data() + c * R::kDH, g.data() + c * R::kDH, lm.data() + c * R::kD, fused != 0, R::libm());
        }
        expect_close(name + " vs libm", cur.data(), lm.data(), cur.size(), 1e-5, 1e-2);
        for (void* p : {static_cast<void*>(dxn), static_cast<void*>(dg), static_cast<void*>(dcur),
                        static_cast<void*>(dcd), static_cast<void*>(dcq)}) {
            CK(cudaFree(p));
        }
    }
    // Combine.
    {
        const std::vector<float> R0 = randn(static_cast<size_t>(T) * R::kDH, rng, 3.f);
        const std::vector<float> o = randn(static_cast<size_t>(T) * R::kD, rng);
        const std::vector<float> inj = randn(static_cast<size_t>(T) * R::kHc, rng, 2.f);
        float *dR = to_dev(R0), *dob = to_dev(o), *dinj = to_dev(inj);
        q4x::k_hc_post<<<dim3(R::kDH / 256, T), 256>>>(dR, dob, dinj);
        CK(cudaGetLastError());
        const std::vector<float> got = to_host(dR, R0.size());
        std::vector<float> want;
        with_oracle("hc_post", [&](const R::Math& m) {
            want = R0;
            for (int c = 0; c < T; ++c) R::hc_post(want.data() + c * R::kDH, o.data() + c * R::kD, inj.data() + c * R::kHc, m);
        });
        expect_bits("hc_post R += o * 2 sigmoid(inj)", got.data(), want.data(), got.size());
        CK(cudaFree(dR));
        CK(cudaFree(dob));
        CK(cudaFree(dinj));
    }
}

// ---- 4. Gated DeltaNet (§3.7).

static void check_gdn(std::mt19937& rng) {
    const int T = 11;  // a full 8-column staging group and a partial one
    const float eps = 1e-6f;
    const int ld = R::kConvC + R::kDInner;  // the qkvz product's column stride
    const std::vector<float> qkvz = randn(static_cast<size_t>(T) * ld, rng, 2.f);
    const std::vector<float> w = randn(static_cast<size_t>(R::kConvC) * 4, rng, 0.5f);
    std::vector<float> state0 = randn(3 * R::kConvC, rng, 2.f);
    // conv
    std::vector<float> conv_gpu;
    {
        float *din = to_dev(qkvz), *ds = to_dev(state0), *dw = to_dev(w), *dout = dev_n<float>(static_cast<size_t>(T) * R::kConvC);
        q4x::k_gdn_conv<<<R::kConvC / 128, 128>>>(din, ld, nullptr, ds, dw, dout, T, nullptr, 0, false);
        CK(cudaGetLastError());
        conv_gpu = to_host(dout, static_cast<size_t>(T) * R::kConvC);
        const std::vector<float> st = to_host(ds, state0.size());
        std::vector<float> want(conv_gpu.size()), wst;
        with_oracle("gdn_conv", [&](const R::Math& m) {
            wst = state0;
            R::gdn_conv(qkvz.data(), ld, wst.data(), w.data(), want.data(), T, m);
        });
        expect_bits("gdn conv (FMA chain + silu), 11 columns", conv_gpu.data(), want.data(), want.size());
        expect_bits("gdn conv state", st.data(), wst.data(), wst.size());
        CK(cudaFree(din));
        CK(cudaFree(ds));
        CK(cudaFree(dw));
        CK(cudaFree(dout));
    }
    // delta rule, on the GPU's conv output
    {
        const std::vector<float> ba = randn(static_cast<size_t>(T) * 2 * R::kHv, rng, 2.f);
        const std::vector<float> dt = randn(R::kHv, rng, 1.f);
        std::vector<float> a(R::kHv);
        std::uniform_real_distribution<float> ua(0.5f, 8.f);
        for (float& x : a) x = -ua(rng);
        const std::vector<float> S0 = randn(static_cast<size_t>(R::kHv) * R::kDk * R::kDk, rng, 0.05f);
        float *dc = to_dev(conv_gpu), *dba = to_dev(ba), *ddt = to_dev(dt), *da = to_dev(a), *dS = to_dev(S0);
        float* dout = dev_n<float>(static_cast<size_t>(T) * R::kDInner);
        q4x::k_gdn<<<dim3(R::kHv, R::kDk / q4x::kGdnRows), 256>>>(dc, dba, ddt, da, dS, dout, T,
                                                                  eps / static_cast<float>(R::kDk),
                                                                  1.0f / std::sqrt(static_cast<float>(R::kDk)), 0,
                                                                  false);
        CK(cudaGetLastError());
        const std::vector<float> out = to_host(dout, static_cast<size_t>(T) * R::kDInner);
        const std::vector<float> S = to_host(dS, S0.size());
        // With the GPU's expf / softplus / sigmoid (the oracle) the remaining difference is the dot products' order
        // and rsqrtf; with libm the decay's expf error compounds over the 11 columns.
        std::vector<float> wS, want(out.size());
        with_oracle("gdn_rule", [&](const R::Math& m) {
            wS = S0;
            R::gdn_rule(conv_gpu.data(), ba.data(), dt.data(), a.data(), wS.data(), want.data(), T, eps, m);
        });
        expect_close("gdn delta rule output, 11 columns", out.data(), want.data(), out.size(), 1e-5, 1e-3);
        // State entries have an RMS of ~0.05: errors are measured against max(|x|, 1e-2) (cancellation in the updates).
        expect_close("gdn delta rule state", S.data(), wS.data(), S.size(), 1e-5, 1e-2);
        wS = S0;
        R::gdn_rule(conv_gpu.data(), ba.data(), dt.data(), a.data(), wS.data(), want.data(), T, eps, R::libm());
        expect_close("gdn delta rule output vs libm", out.data(), want.data(), out.size(), 1e-4, 1e-3);
        // gated norm on the GPU's delta-rule output
        const std::vector<float> nw = randn(R::kDk, rng, 0.2f, 1.f);
        float *dnw = to_dev(nw), *dz = to_dev(qkvz), *dyd = dev_n<float>(out.size() / 32);
        int8_t* dyq = dev_n<int8_t>(out.size());
        float* dyf = dev_n<float>(out.size());
        q4x::k_gdn_gated_norm<<<dim3(R::kHv, T), 128>>>(dout, dz, dnw, dyq, dyd, eps, dyf);
        CK(cudaGetLastError());
        const std::vector<float> y = to_host(dyf, out.size());
        std::vector<float> wy(out.size());
        for (int c = 0; c < T; ++c) {
            R::gdn_gated_norm(out.data() + c * R::kDInner, qkvz.data() + static_cast<size_t>(c) * ld + R::kConvC,
                              nw.data(), wy.data() + c * R::kDInner, eps, R::libm());
        }
        expect_close("gdn gated norm (RMSNorm x w x sigmoid(z))", y.data(), wy.data(), y.size(), 1e-5, 1e-3);
        expect_q8("gdn gated norm", y, to_host(dyq, y.size()), to_host(dyd, y.size() / 32));
        for (void* p : {static_cast<void*>(dc), static_cast<void*>(dba), static_cast<void*>(ddt),
                        static_cast<void*>(da), static_cast<void*>(dS), static_cast<void*>(dout),
                        static_cast<void*>(dnw), static_cast<void*>(dz), static_cast<void*>(dyd),
                        static_cast<void*>(dyq), static_cast<void*>(dyf)}) {
            CK(cudaFree(p));
        }
    }
}

// ---- 5. Attention (§3.8): q/k norm + RoPE + fp16 cache, then dense GQA-8 attention with the sigmoid gate.

static void check_attn(std::mt19937& rng) {
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1e7f, -2.0f / 64.0f);
    const int max_seq = 640;
    const std::vector<float> qw = randn(R::kHd, rng, 0.2f, 1.f), kw = randn(R::kHd, rng, 0.2f, 1.f);
    float *dqw = to_dev(qw), *dkw = to_dev(kw);
    __half *dkc = dev_n<__half>(static_cast<size_t>(max_seq) * R::kHkv * R::kHd),
           *dvc = dev_n<__half>(static_cast<size_t>(max_seq) * R::kHkv * R::kHd);
    // Fill the cache [0, 600) through the prep kernel in chunks, then run attention for the last chunk.
    const int pos_last = 597, T_last = 3;
    std::vector<float> qg_last, q_last;
    double worst_q = 0, worst_k = 0;
    for (int pos = 0; pos < pos_last + T_last;) {
        const int T = pos >= pos_last ? T_last : std::min(64, pos_last - pos);
        const std::vector<float> qg = randn(static_cast<size_t>(T) * R::kHq * 2 * R::kHd, rng, 2.f);
        const std::vector<float> k = randn(static_cast<size_t>(T) * R::kHkv * R::kHd, rng, 2.f);
        const std::vector<float> v = randn(static_cast<size_t>(T) * R::kHkv * R::kHd, rng, 1.f);
        float *dqg = to_dev(qg), *dk = to_dev(k), *dv = to_dev(v), *dq = dev_n<float>(static_cast<size_t>(T) * R::kHq * R::kHd);
        q4x::k_attn_prep<<<dim3((R::kHq + R::kHkv + 7) / 8, T), 256>>>(dqg, dk, dv, dqw, dkw, dq, dkc, dvc, pos, eps,
                                                                        theta_scale);
        CK(cudaGetLastError());
        const std::vector<float> q = to_host(dq, static_cast<size_t>(T) * R::kHq * R::kHd);
        const std::vector<__half> kh = to_host(dkc + static_cast<size_t>(pos) * R::kHkv * R::kHd,
                                               static_cast<size_t>(T) * R::kHkv * R::kHd);
        for (int c = 0; c < T; ++c) {
            std::vector<float> wq(R::kHq * R::kHd), wk(R::kHkv * R::kHd);
            with_oracle("attn_prep", [&](const R::Math& m) {
                R::attn_prep(qg.data() + c * R::kHq * 2 * R::kHd, k.data() + c * R::kHkv * R::kHd, qw.data(),
                             kw.data(), pos + c, eps, theta_scale, wq.data(), wk.data(), m);
            });
            for (size_t i = 0; i < wq.size(); ++i) {
                const double e = std::fabs(q[c * wq.size() + i] - wq[i]) / std::fmax(std::fabs(wq[i]), 1.0);
                if (!(e <= worst_q)) worst_q = e;  // NaN sticks
            }
            for (size_t i = 0; i < wk.size(); ++i) {
                const float g = __half2float(kh[c * wk.size() + i]);
                const double e = std::fabs(g - wk[i]) / std::fmax(std::fabs(wk[i]), 1.0);
                if (!(e <= worst_k)) worst_k = e;
            }
        }
        if (pos >= pos_last) {
            qg_last = qg;
            q_last = q;
        }
        CK(cudaFree(dqg));
        CK(cudaFree(dk));
        CK(cudaFree(dv));
        CK(cudaFree(dq));
        pos += T;
    }
    // The reference takes the GPU's exp2 / log2 / cos / sin (the oracle: rope.cu's fast-math sin.approx and
    // cos.approx, whose absolute error grows with the angle, ~2e-4 at 600 rad); what remains is the RMSNorm sum's
    // order and rsqrtf, measured against max(|x|, 1) (the heads are RMS-normalized: the rotation's cancellation makes
    // small entries' relative error meaningless). k is stored in fp16: half an fp16 ulp, 4.9e-4, plus that.
    const bool ok_q = worst_q <= 1e-5, ok_k = worst_k <= 1e-3;
    std::printf("%-52s max rel err %.3g (tol 1e-5): %s\n", "attn prep q (RMSNorm x w, RoPE), pos 0..599", worst_q,
                ok_q ? "ok" : "FAIL");
    std::printf("%-52s max rel err %.3g (tol 1e-3, fp16): %s\n", "attn prep k into the fp16 cache", worst_k,
                ok_k ? "ok" : "FAIL");
    g_bad += !ok_q + !ok_k;
    // Attention for the last 3 columns (keys [0, 598..600)).
    {
        const int T = T_last;
        float *dq = to_dev(q_last), *dqg = to_dev(qg_last), *dy = dev_n<float>(static_cast<size_t>(T) * R::kHq * R::kHd);
        q4x::k_attn<<<dim3(R::kHq / q4x::kAttnNr, T), 256>>>(dq, dkc, dvc, dqg, dy, pos_last);
        CK(cudaGetLastError());
        const std::vector<float> y = to_host(dy, static_cast<size_t>(T) * R::kHq * R::kHd);
        const size_t nkv = static_cast<size_t>(pos_last + T) * R::kHkv * R::kHd;
        const std::vector<__half> kh = to_host(dkc, nkv), vh = to_host(dvc, nkv);
        std::vector<float> kf(nkv), vf(nkv);
        for (size_t i = 0; i < nkv; ++i) {
            kf[i] = __half2float(kh[i]);
            vf[i] = __half2float(vh[i]);
        }
        std::vector<float> want(y.size());
        for (int c = 0; c < T; ++c) {
            R::attn(q_last.data() + c * R::kHq * R::kHd, kf.data(), vf.data(), qg_last.data() + c * R::kHq * 2 * R::kHd,
                    pos_last + c + 1, want.data() + c * R::kHq * R::kHd, R::libm());
        }
        expect_close("attention GQA 8 x sigmoid(gate), 598..600 keys", y.data(), want.data(), y.size(), 1e-5, 1e-2);
        CK(cudaFree(dq));
        CK(cudaFree(dqg));
        CK(cudaFree(dy));
    }
    CK(cudaFree(dqw));
    CK(cudaFree(dkw));
    CK(cudaFree(dkc));
    CK(cudaFree(dvc));
}

// ---- 6. MoE (§3.9): router, SwiGLU, expert sum.

// The routed experts' activation (core/expert_act.h): GPU = CPU bitwise.

static __global__ void k_expert_silu_probe(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hyperburn::expert::expert_silu(x[i]);
}

static void check_expert_silu() {
    // Every 257th float, infinities and NaN left out.
    std::vector<float> x;
    for (uint32_t b = 0; b < 0x7f800000u; b += 257) {
        for (const uint32_t u : {b, b | 0x80000000u}) {
            float v;
            std::memcpy(&v, &u, 4);
            x.push_back(v);
        }
    }
    float *dx = to_dev(x), *dy = dev_n<float>(x.size());
    k_expert_silu_probe<<<static_cast<int>((x.size() + 255) / 256), 256>>>(dx, dy, static_cast<int>(x.size()));
    CK(cudaGetLastError());
    const std::vector<float> got = to_host(dy, x.size());
    std::vector<float> want(x.size());
    for (size_t i = 0; i < x.size(); ++i) want[i] = hyperburn_cpu_expert_silu(x[i]);
    expect_bits("expert_silu, every 257th float", got.data(), want.data(), x.size());
    CK(cudaFree(dx));
    CK(cudaFree(dy));
}

// gate, up: whole columns of kFf values.
static void check_expert_swiglu(const std::string& what, const std::vector<float>& gate, const std::vector<float>& up) {
    const int n = q4x::kFf, N = static_cast<int>(gate.size()), cols = N / n;
    float *dg = to_dev(gate), *du = to_dev(up), *dd = dev_n<float>(N / 32);
    int8_t* dq = dev_n<int8_t>(N);
    q4x::k_swiglu_expert<<<dim3(n / 256, cols), 256>>>(dg, du, dq, dd, n);
    CK(cudaGetLastError());
    std::vector<int8_t> q(N);
    std::vector<float> d(N / 32);
    hyperburn::cpu::expert_swiglu_quant(hyperburn::cpu::Isa::Scalar, gate.data(), up.data(), q.data(), d.data(), N);
    expect_bits("expert swiglu q8_1 values, " + what, to_host(dq, N).data(), q.data(), q.size());
    expect_bits("expert swiglu q8_1 scales, " + what, to_host(dd, N / 32).data(), d.data(), d.size());
    CK(cudaFree(dg));
    CK(cudaFree(du));
    CK(cudaFree(dd));
    CK(cudaFree(dq));
}

static void check_expert_act(std::mt19937& rng) {
    check_expert_silu();
    const size_t N = static_cast<size_t>(2048) * q4x::kFf;
    const std::vector<float> gate = randn(N, rng, 3.f), up = randn(N, rng);
    check_expert_swiglu("model-like", gate, up);
    // Blocks of every magnitude: the scales leave the fp16 range below, the products and quotients the normal floats.
    std::vector<float> small = randn(N, rng);
    for (size_t i = 0; i < N; ++i) small[i] = std::ldexp(small[i], -static_cast<int>(i / 32 % 150));
    check_expert_swiglu("small up", gate, small);
    check_expert_swiglu("small gate", small, up);
    // Any magnitude below 2; then all finite numbers with an even exponent, where many scales are beyond fp16 and many
    // products overflow.
    for (const uint32_t mask : {0xbfffffffu, 0xff7fffffu}) {
        std::vector<float> a(N), b(N);
        for (std::vector<float>* v : {&a, &b}) {
            for (float& x : *v) {
                const uint32_t u = static_cast<uint32_t>(rng()) & mask;
                std::memcpy(&x, &u, 4);
            }
        }
        check_expert_swiglu(mask == 0xbfffffffu ? "any bits below 2" : "any finite bits", a, b);
    }
    std::vector<float> large = randn(N, rng);
    for (size_t i = 0; i < N; ++i) large[i] = std::ldexp(large[i], static_cast<int>(i / 32 % 125));
    check_expert_swiglu("large up", gate, large);
    // Pairs of special values, each in a block whose other values are zero, small or ordinary.
    const float special[] = {0.f,    87.f,   88.5f,  1e30f,  0x1p-126f, 0x1.fffffcp-127f, 0x1.fffffep-126f, 0x1p-125f,
                             1e-45f, 1e-40f, 1.f,    0.3465736f, 1e-20f, 0x1p-24f, 0x1p-25f, 0x1p-14f, 127.f, 30.f,
                             // d reaches 65,520, the first scale beyond fp16, at 128 * 65008.125.
                             128.f,  65008.125f, 0x1.fbe03ep+15f, 200.f, 3e38f, 0x1.fffffep+127f};
    std::vector<float> sg, su;
    for (const float g : special) {
        for (const float u : special) {
            for (int signs = 0; signs < 4; ++signs) {
                const float gs = signs & 1 ? -g : g, us = signs & 2 ? -u : u;
                for (const float filler : {0.f, 1e-37f, 1e-5f, 1.f}) {
                    const size_t at = sg.size() + rng() % 32;
                    for (const float x : randn(32, rng, 4.f)) sg.push_back(x);
                    for (const float x : randn(32, rng)) su.push_back(x * filler);
                    sg[at] = gs;
                    su[at] = us;
                }
            }
        }
    }
    // Quotients of k + 1/2 and their neighbours: silu(128) = 128, and d = 128.
    for (int k = 0; k < 127; ++k) {
        for (int i = 0; i < 32; ++i) sg.push_back(128.f);
        const float half = k + 0.5f, below = std::nextafter(half, 0.f), above = std::nextafter(half, 128.f);
        for (const float x : {127.f, half, -half, below, -below, above, -above, 0.f}) su.push_back(x);
        su.resize(sg.size(), 0.f);
    }
    while (sg.size() % q4x::kFf != 0) {
        sg.push_back(0.f);
        su.push_back(0.f);
    }
    check_expert_swiglu("special values", sg, su);
}

// rows x K random weights: random bytes with finite scales of a model's size.
static std::vector<uint8_t> random_quant(int code, int rows, int K, std::mt19937& rng) {
    const size_t bb = akd::qt_block_bytes(code);
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * akd::qt_bytes(code, static_cast<size_t>(K)));
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : buf) b = static_cast<uint8_t>(byte(rng));
    for (size_t blk = 0; blk < buf.size() / bb; ++blk) {
        const __half d = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -9 - byte(rng) % 5));
        std::memcpy(&buf[blk * bb + (code == akd::kQtQ6_K ? 208 : 0)], &d, 2);
        if (code == akd::kQtQ5_K || code == akd::kQtQ4_K) {
            const __half dm = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -11 - byte(rng) % 5));
            std::memcpy(&buf[blk * bb + 2], &dm, 2);
        }
    }
    return buf;
}

// k_gemv_ll of one column.
template <int code>
static void one_gemv(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int rows, int K) {
    const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
    q4x::k_gemv_ll<code, 1><<<(rows + per_block - 1) / per_block, 128>>>(W, xq, xd, y, rows, rows, K, 1);
}

// k_expert_tiles in tiles of up to C columns: uses u = 0 .. are of experts[u], in ascending order, and use at[u].
template <int code, int R, int C, int part>
static void expert_tiles(const std::vector<int>& experts, const std::vector<int>& at, const uint8_t* pool,
                         size_t stride, size_t off0, size_t off1, const int8_t* xq, const float* xd, float* y0,
                         float* y1, int rows) {
    std::vector<q4x::ExpertTile> tiles;
    for (int u = 0; u < static_cast<int>(experts.size()); ++u) {
        if (u == 0 || experts[u] != experts[u - 1] || tiles.back().n == C) {
            tiles.push_back({pool + experts[u] * stride, u, 0});
        }
        ++tiles.back().n;
    }
    q4x::ExpertTile* dtiles = to_dev(tiles);
    int* duses = to_dev(at);
    const int per_block = akd::qgemm_ll_rows_per_block(q4x::expert_tile_K(part));
    const dim3 grid(tiles.size(), (part == q4x::kGateUp ? 2 : 1) * ((rows + per_block - 1) / per_block));
    q4x::k_expert_tiles<code, R, C, part><<<grid, akd::qgemm_ll_threads(R)>>>(dtiles, duses, off0, off1, xq, xd, y0, y1,
                                                                             rows);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaFree(dtiles));
    CK(cudaFree(duses));
}

// The grouped expert kernels and the tiles of wide passes against k_gemv_ll and k_swiglu_expert, bitwise: T columns of
// 8 random experts out of 16 (columns share experts), all of format `code`, a third of the pairs null. A null pair's
// outputs must keep what they held.
template <int code>
static void check_expert_group(const char* name, std::mt19937& rng) {
    const int n_pool = 16;
    const size_t g_sz = akd::qt_bytes(code, R::kD) * q4x::kFf, d_sz = akd::qt_bytes(code, q4x::kFf) * R::kD;
    const size_t ou = (g_sz + 255) / 256 * 256, od = 2 * ou, stride = od + (d_sz + 255) / 256 * 256;
    std::vector<uint8_t> pool(n_pool * stride);
    for (int x = 0; x < n_pool; ++x) {
        const std::vector<uint8_t> g = random_quant(code, q4x::kFf, R::kD, rng);
        const std::vector<uint8_t> u = random_quant(code, q4x::kFf, R::kD, rng);
        const std::vector<uint8_t> d = random_quant(code, R::kD, q4x::kFf, rng);
        std::memcpy(&pool[x * stride], g.data(), g_sz);
        std::memcpy(&pool[x * stride + ou], u.data(), g_sz);
        std::memcpy(&pool[x * stride + od], d.data(), d_sz);
    }
    uint8_t* dpool = to_dev(pool);
    std::vector<const uint8_t*> bases;
    for (int x = 0; x < n_pool; ++x) bases.push_back(dpool + x * stride);
    for (const int T : {1, 2, 7, 16, 40}) {
        const int P = T * R::kNUsed;
        const std::vector<float> cur = randn(static_cast<size_t>(T) * R::kD, rng);
        float *dcur = to_dev(cur), *dcd = dev_n<float>(cur.size() / 32);
        int8_t* dcq = dev_n<int8_t>(cur.size());
        q4x::k_quant<<<static_cast<unsigned>((cur.size() + 255) / 256), 256>>>(dcur, dcq, dcd, cur.size());

        // Every column's 8 experts are distinct, as the router's are. Pair 0 is null and pair 1 is not.
        std::vector<int> expert(P);
        std::vector<const uint8_t*> ptrs(P);
        for (int c = 0; c < T; ++c) {
            std::vector<int> ids(n_pool);
            for (int x = 0; x < n_pool; ++x) ids[x] = x;
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int k = 0; k < R::kNUsed; ++k) {
                const int p = c * R::kNUsed + k;
                const bool null = p == 0 || (p != 1 && rng() % 3 == 0);
                expert[p] = null ? -1 : ids[k];
                ptrs[p] = null ? nullptr : bases[ids[k]];
            }
        }

        // Pair by pair.
        const size_t nf = static_cast<size_t>(P) * q4x::kFf, ny = static_cast<size_t>(P) * R::kD;
        float *dwg = dev_n<float>(nf), *dwu = dev_n<float>(nf), *dwsd = dev_n<float>(nf / 32),
              *dwant = dev_n<float>(ny);
        int8_t* dwsq = dev_n<int8_t>(nf);
        for (int p = 0; p < P; ++p) {
            if (!ptrs[p]) continue;
            const size_t c = static_cast<size_t>(p / R::kNUsed) * R::kD, f = static_cast<size_t>(p) * q4x::kFf;
            one_gemv<code>(ptrs[p], dcq + c, dcd + c / 32, dwg + f, q4x::kFf, R::kD);
            one_gemv<code>(ptrs[p] + ou, dcq + c, dcd + c / 32, dwu + f, q4x::kFf, R::kD);
            q4x::k_swiglu_expert<<<q4x::kFf / 256, 256>>>(dwg + f, dwu + f, dwsq + f, dwsd + f / 32, q4x::kFf);
            one_gemv<code>(ptrs[p] + od, dwsq + f, dwsd + f / 32, dwant + static_cast<size_t>(p) * R::kD, R::kD,
                           q4x::kFf);
        }
        CK(cudaGetLastError());
        const std::string what = std::string("expert group ") + name + " T " + std::to_string(T);
        const auto same = [&](const std::string& of, const auto* got, const auto* want, size_t n) {
            using Bits = std::conditional_t<sizeof(*got) == 4, uint32_t, int8_t>;
            expect_bits(of, to_host(reinterpret_cast<const Bits*>(got), n).data(),
                        to_host(reinterpret_cast<const Bits*>(want), n).data(), n);
        };

        // In tiles: the uses sorted by expert.
        std::vector<int> at, of_expert;
        for (int x = 0; x < n_pool; ++x) {
            for (int p = 0; p < P; ++p) {
                if (expert[p] != x) continue;
                at.push_back(p);
                of_expert.push_back(x);
            }
        }
        const auto check_tiles = [&](auto r, auto cols) {
            constexpr int TR = decltype(r)::value, TC = decltype(cols)::value;
            const int n = static_cast<int>(at.size());
            const size_t mf = static_cast<size_t>(n) * q4x::kFf;
            float *g = dev_n<float>(mf), *u = dev_n<float>(mf), *g1 = dev_n<float>(mf), *sd = dev_n<float>(mf / 32),
                  *y = dev_n<float>(ny), *y1 = dev_n<float>(ny);
            int8_t* sq = dev_n<int8_t>(mf);
            expert_tiles<code, TR, TC, q4x::kGateUp>(of_expert, at, dpool, stride, 0, ou, dcq, dcd, g, u, q4x::kFf);
            expert_tiles<code, TR, TC, q4x::kOneIn>(of_expert, at, dpool, stride, ou, 0, dcq, dcd, g1, nullptr,
                                                    q4x::kFf);
            q4x::k_swiglu_expert<<<dim3(q4x::kFf / 256, n), 256>>>(g, u, sq, sd, q4x::kFf);
            expert_tiles<code, TR, TC, q4x::kDown>(of_expert, at, dpool, stride, od, 0, sq, sd, y, nullptr, R::kD);
            const std::string tile = what + " tile " + std::to_string(TR) + "x" + std::to_string(TC);
            same(tile + " up alone", g1, u, mf);
            same(tile + " ybuf", y, dwant, ny);

            // As if the CPU had computed them: place i of its outputs is use at[n - 1 - i].
            void* pinned = nullptr;
            CK(cudaHostAlloc(&pinned, static_cast<size_t>(n) * R::kD * sizeof(float), cudaHostAllocDefault));
            const std::vector<float> out = to_host(y, ny);
            std::vector<int2> from(n);
            for (int i = 0; i < n; ++i) {
                from[i] = {i, at[n - 1 - i]};
                std::memcpy(static_cast<float*>(pinned) + static_cast<size_t>(i) * R::kD,
                            &out[static_cast<size_t>(from[i].y) * R::kD], R::kD * sizeof(float));
            }
            int2* dfrom = dev_n<int2>(n);
            CK(cudaMemcpy(dfrom, from.data(), n * sizeof(int2), cudaMemcpyHostToDevice));
            q4x::k_cpu_outputs<<<dim3(R::kD / 256, n), 256>>>(static_cast<const float*>(pinned), dfrom, y1);
            CK(cudaGetLastError());
            same(tile + " from the host", y1, dwant, ny);
            CK(cudaFreeHost(pinned));
            for (void* p : {static_cast<void*>(g), static_cast<void*>(u), static_cast<void*>(g1),
                            static_cast<void*>(sd), static_cast<void*>(y), static_cast<void*>(y1),
                            static_cast<void*>(sq), static_cast<void*>(dfrom)}) {
                CK(cudaFree(p));
            }
        };
        using std::integral_constant;
        check_tiles(integral_constant<int, 8>{}, integral_constant<int, 4>{});
        check_tiles(integral_constant<int, 8>{}, integral_constant<int, 8>{});
        check_tiles(integral_constant<int, 8>{}, integral_constant<int, 16>{});

        // Grouped.
        const uint8_t** dptrs = to_dev(ptrs);
        float *dgg = dev_n<float>(nf), *dgu = dev_n<float>(nf), *dg1 = dev_n<float>(nf), *dgsd = dev_n<float>(nf / 32),
              *dgot = dev_n<float>(ny);
        int8_t* dgsq = dev_n<int8_t>(nf);
        q4x::k_expert_gemv_group<code, 2><<<q4x::expert_group_grid(code, 2, q4x::kFf, P), q4x::kExpertGroupThreads>>>(
            dptrs, 0, ou, R::kNUsed, dcq, dcd, dgg, dgu, q4x::kFf, R::kD);
        q4x::k_expert_gemv_group<code, 1><<<q4x::expert_group_grid(code, 1, q4x::kFf, P), q4x::kExpertGroupThreads>>>(
            dptrs, 0, 0, R::kNUsed, dcq, dcd, dg1, nullptr, q4x::kFf, R::kD);
        q4x::k_swiglu_expert_group<<<dim3(q4x::kFf / 256, P), 256>>>(dptrs, dgg, dgu, dgsq, dgsd);
        q4x::k_expert_gemv_group<code, 1><<<q4x::expert_group_grid(code, 1, R::kD, P), q4x::kExpertGroupThreads>>>(
            dptrs, od, 0, 1, dgsq, dgsd, dgot, nullptr, R::kD, q4x::kFf);
        CK(cudaGetLastError());
        same(what + " gate", dgg, dwg, nf);
        same(what + " up", dgu, dwu, nf);
        same(what + " gate alone", dg1, dwg, nf);
        same(what + " activation values", dgsq, dwsq, nf);
        same(what + " activation scales", dgsd, dwsd, nf / 32);
        same(what + " ybuf", dgot, dwant, ny);
        for (void* p : {static_cast<void*>(dcur), static_cast<void*>(dcd), static_cast<void*>(dcq),
                        static_cast<void*>(dwg), static_cast<void*>(dwu), static_cast<void*>(dwsd),
                        static_cast<void*>(dwsq), static_cast<void*>(dwant), static_cast<void*>(dptrs),
                        static_cast<void*>(dgg), static_cast<void*>(dgu), static_cast<void*>(dg1),
                        static_cast<void*>(dgsd), static_cast<void*>(dgot), static_cast<void*>(dgsq)}) {
            CK(cudaFree(p));
        }
    }
    CK(cudaFree(dpool));
}

// ---- The fused kernels (qwen4exp_fused.cuh, qwen4exp_hybrid.cuh) against the kernels they replace, bitwise.

// Device buffers of one check, freed together.
struct Pool {
    std::vector<void*> all;
    ~Pool() {
        for (void* p : all) CK(cudaFree(p));
    }
    template <typename T>
    T* to(const std::vector<T>& h) {
        T* p = to_dev(h);
        all.push_back(p);
        return p;
    }
    template <typename T>
    T* n(size_t n) {
        T* p = dev_n<T>(n);
        all.push_back(p);
        return p;
    }
};

// Bit patterns, so that the filling of untouched values (a NaN) compares equal to itself.
static void expect_same(const std::string& what, const float* got, const float* want, size_t n) {
    expect_bits(what, to_host(reinterpret_cast<const uint32_t*>(got), n).data(),
                to_host(reinterpret_cast<const uint32_t*>(want), n).data(), n);
}

static void expect_same(const std::string& what, const int8_t* got, const int8_t* want, size_t n) {
    expect_bits(what, to_host(got, n).data(), to_host(want, n).data(), n);
}

static void check_fused_hc(std::mt19937& rng) {
    using namespace q4x;
    for (int T = 1; T <= kFusedMaxCols; ++T) {
        Pool m;
        const float* xn = m.to(randn(static_cast<size_t>(T) * kDH, rng));
        const uint8_t* up = m.to(random_quant(kTrunkCode, kDH, kLow, rng));
        struct Out {
            float *cur, *cd, *inj;
            int8_t* cq;
        };
        auto out = [&] {
            return Out{m.n<float>(static_cast<size_t>(T) * kD), m.n<float>(static_cast<size_t>(T) * kD / 32),
                       m.n<float>(static_cast<size_t>(T) * kHc), m.n<int8_t>(static_cast<size_t>(T) * kD)};
        };
        for (const bool head : {false, true}) {
            const int di_rows = head ? kLow : kInjRows;
            const float* y = m.to(randn(static_cast<size_t>(T) * di_rows, rng, 6.f));
            const Out a = out(), b = out();
            int8_t* loq = m.n<int8_t>(static_cast<size_t>(T) * kLow);
            float *lod = m.n<float>(static_cast<size_t>(T) * kLow / 32), *g = m.n<float>(static_cast<size_t>(T) * kDH);
            k_hc_lo<<<T, 256>>>(y, di_rows, loq, lod, head ? nullptr : a.inj);
            k_gemv_s32<1><<<dim3((kDH + kTrunkRows - 1) / kTrunkRows, T), 128>>>(up, loq, lod, g, kDH, kDH, kLow, T);
            if (head) {
                k_hc_pre<false><<<dim3(kD / 256, T), 256>>>(xn, g, a.cur, a.cq, a.cd);
                switch (T) {
                    case 1: k_hc_up_pre<false, 1><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, nullptr); break;
                    case 2: k_hc_up_pre<false, 2><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, nullptr); break;
                    case 3: k_hc_up_pre<false, 3><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, nullptr); break;
                    case 4: k_hc_up_pre<false, 4><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, nullptr); break;
                    case 5: k_hc_up_pre<false, 5><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, nullptr); break;
                    case 6: k_hc_up_pre<false, 6><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, nullptr); break;
                }
            } else {
                k_hc_pre<true><<<dim3(kD / 256, T), 256>>>(xn, g, a.cur, a.cq, a.cd);
                switch (T) {
                    case 1: k_hc_up_pre<true, 1><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, b.inj); break;
                    case 2: k_hc_up_pre<true, 2><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, b.inj); break;
                    case 3: k_hc_up_pre<true, 3><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, b.inj); break;
                    case 4: k_hc_up_pre<true, 4><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, b.inj); break;
                    case 5: k_hc_up_pre<true, 5><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, b.inj); break;
                    case 6: k_hc_up_pre<true, 6><<<kD / 32, kHcUpThreads>>>(y, di_rows, up, xn, b.cur, b.cq, b.cd, b.inj); break;
                }
            }
            CK(cudaGetLastError());
            const std::string what =
                (head ? "fused hc_up_pre (output head) T " : "fused hc_up_pre (trunk) T ") + std::to_string(T);
            expect_same(what, b.cur, a.cur, static_cast<size_t>(T) * kD);
            expect_same(what + " q8_1 values", b.cq, a.cq, static_cast<size_t>(T) * kD);
            expect_same(what + " q8_1 scales", b.cd, a.cd, static_cast<size_t>(T) * kD / 32);
            expect_same(what + " inject", b.inj, a.inj, static_cast<size_t>(T) * kHc);
        }
    }
}

// The numbers of columns that the kernels of wide passes are compared at.
constexpr int kColumns[] = {1, 2, 7, 16, 1000, 1024};

// k_hc_add_norm and k_hc_mix against k_hc_post, k_hc_norm, k_gemv_ll and k_hc_pre, bitwise; nothing may be written past
// the last column.
template <int code>
static void check_mix(const char* name, std::mt19937& rng) {
    using namespace q4x;
    const float eps = 1e-6f;
    for (const int T : kColumns) {
        Pool m;
        const size_t cols = T + 1, n = cols * kDH;
        std::vector<float> residual = randn(n, rng, 2.f);
        for (size_t i = 0; i < n; ++i) residual[i] = std::ldexp(residual[i], static_cast<int>(i / kD % 7) - 3);
        const float* o = m.to(randn(static_cast<size_t>(T) * kD, rng));
        const float* inj = m.to(randn(static_cast<size_t>(T) * kHc, rng, 2.f));
        const float* gamma = m.to(randn(kDH, rng, 0.2f, 1.f));
        const uint8_t* up = m.to(random_quant(code, kDH, kLow, rng));
        // A whole tile of columns is read.
        const size_t lo_n = static_cast<size_t>(std::max(T, kHcMixCols)) * kLow;
        int8_t* loq = m.n<int8_t>(lo_n);
        float* lod = m.n<float>(lo_n / 32);
        const float* lo = m.to(randn(static_cast<size_t>(T) * kLow, rng));
        k_quant<<<T, 256>>>(lo, loq, lod, static_cast<size_t>(T) * kLow);
        const std::string at = std::string(" ") + name + " T " + std::to_string(T);
        const auto norm = [&](auto add) {
            constexpr bool kAdd = decltype(add)::value;
            float *Ra = m.to(residual), *Rb = m.to(residual), *xn = m.n<float>(n), *da = m.n<float>(n / 32),
                  *db = m.n<float>(n / 32), *inv = m.n<float>(cols * kHc);
            int8_t *qa = m.n<int8_t>(n), *qb = m.n<int8_t>(n);
            if (kAdd) k_hc_post<<<dim3(kDH / 256, T), 256>>>(Ra, o, inj);
            k_hc_norm<<<dim3(kHc, T), 256>>>(Ra, gamma, xn, qa, da, eps);
            k_hc_add_norm<kAdd><<<dim3(kHc, T), 256>>>(Rb, o, inj, gamma, inv, qb, db, eps);
            CK(cudaGetLastError());
            const std::string what = (kAdd ? "hc_add_norm" : "hc_add_norm (norm alone)") + at;
            expect_same(what + " residual", Rb, Ra, n);
            expect_same(what + " q8_1 values", qb, qa, n);
            expect_same(what + " q8_1 scales", db, da, n / 32);
            struct Normed {
                float *R, *xn, *inv;
            };
            return Normed{Rb, xn, inv};
        };
        (void)norm(std::false_type{});
        const auto normed = norm(std::true_type{});
        float *g = m.n<float>(n), *ca = m.n<float>(cols * kD), *cb = m.n<float>(cols * kD),
              *da = m.n<float>(cols * kD / 32), *db = m.n<float>(cols * kD / 32);
        int8_t *qa = m.n<int8_t>(cols * kD), *qb = m.n<int8_t>(cols * kD);
        const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
        k_gemv_ll<code, 1><<<dim3((kDH + per_block - 1) / per_block, T), 128>>>(up, loq, lod, g, kDH, kDH, kLow, T);
        k_hc_pre<true><<<dim3(kD / 256, T), 256>>>(normed.xn, g, ca, qa, da);
        k_hc_mix<code><<<hc_mix_grid(T), kHcMixThreads>>>(normed.R, normed.inv, gamma, up, loq, lod, cb, qb, db, T);
        CK(cudaGetLastError());
        expect_same("hc_mix" + at, cb, ca, cols * kD);
        expect_same("hc_mix q8_1 values" + at, qb, qa, cols * kD);
        expect_same("hc_mix q8_1 scales" + at, db, da, cols * kD / 32);
    }
}

// k_attn_columns against k_attn, bitwise: on the first ranks, which have fewer keys than a warp takes at a time, up to
// the last dense rank (2050), and sparse from the next one on, against k_attn on a cache of only the cells chosen.
static void check_attn_columns(std::mt19937& rng) {
    using namespace q4x;
    Pool m;
    const int first_sparse = kIdxTopK + kIdxPool - 1, cells = first_sparse + 1024;
    const size_t n_cache = static_cast<size_t>(cells) * kHkv * kHd;
    const auto half = [&] {
        const std::vector<float> f = randn(n_cache, rng);
        std::vector<__half> h(n_cache);
        for (size_t i = 0; i < n_cache; ++i) h[i] = __float2half(f[i]);
        return h;
    };
    const std::vector<__half> hk = half(), hv = half();
    const __half *kc = m.to(hk), *vc = m.to(hv);
    const size_t cell = static_cast<size_t>(kHkv) * kHd, block = kIdxPool * cell;
    std::vector<__half> chosen((kIdxTopK + kIdxPool) * cell);
    __half *kc1 = m.n<__half>(chosen.size()), *vc1 = m.n<__half>(chosen.size());
    for (const int T : kColumns) {
        Pool t;
        const size_t n = static_cast<size_t>(T + 1) * kHq * kHd;
        const float *q = t.to(randn(static_cast<size_t>(T) * kHq * kHd, rng));
        const float *qg = t.to(randn(static_cast<size_t>(T) * kHq * 2 * kHd, rng));
        for (const int pos0 : {0, 500, first_sparse - T}) {
            float *want = t.n<float>(n), *got = t.n<float>(n);
            k_attn<<<dim3(kHq / kAttnNr, T), 256>>>(q, kc, vc, qg, want, pos0);
            k_attn_columns<false><<<dim3(kHkv, T), 256>>>(q, kc, vc, qg, nullptr, got, pos0);
            CK(cudaGetLastError());
            expect_same("attn_columns dense, ranks " + std::to_string(pos0) + ".." + std::to_string(pos0 + T - 1), got,
                        want, n);
        }
        std::vector<int> sel(static_cast<size_t>(T) * kIdxTopBlocks);
        for (int c = 0; c < T; ++c) {  // blocks that the column sees, ascending
            std::vector<int> all((first_sparse + c + 1) / kIdxPool);
            for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int>(i);
            std::shuffle(all.begin(), all.end(), rng);
            std::sort(all.begin(), all.begin() + kIdxTopBlocks);
            std::copy(all.begin(), all.begin() + kIdxTopBlocks, sel.begin() + static_cast<size_t>(c) * kIdxTopBlocks);
        }
        const int* dsel = t.to(sel);
        float *want = t.n<float>(n), *got = t.n<float>(n);
        for (int c = 0; c < T; ++c) {
            const int seen = first_sparse + c + 1, tail = seen % kIdxPool;
            for (const auto& [from, to] : {std::make_pair(&hk, kc1), std::make_pair(&hv, vc1)}) {
                for (int i = 0; i < kIdxTopBlocks; ++i) {
                    const size_t b = sel[static_cast<size_t>(c) * kIdxTopBlocks + i];
                    std::copy_n(from->begin() + b * block, block, chosen.begin() + i * block);
                }
                std::copy_n(from->begin() + (seen - tail) * cell, tail * cell, chosen.begin() + kIdxTopK * cell);
                CK(cudaMemcpy(to, chosen.data(), chosen.size() * sizeof(__half), cudaMemcpyHostToDevice));
            }
            const size_t at = static_cast<size_t>(c) * kHq * kHd;
            k_attn<<<dim3(kHq / kAttnNr, 1), 256>>>(q + at, kc1, vc1, qg + 2 * at, want + at, kIdxTopK + tail - 1);
            CK(cudaDeviceSynchronize());  // before the next column's cells
        }
        k_attn_columns<true><<<dim3(kHkv, T), 256>>>(q, kc, vc, qg, dsel, got, first_sparse);
        CK(cudaGetLastError());
        expect_same("attn_columns sparse, ranks 2051.." + std::to_string(first_sparse + T - 1), got, want, n);
    }
}

// k_router_post and k_hand_finish: the kernels at both ends of a layer's handoff, here with a host that has already
// answered (or, given_up, with a pass that was given up).
static void check_fused_handoff(std::mt19937& rng) {
    using namespace q4x;
    for (int T = 1; T <= kFusedMaxCols; ++T) {
        Pool m;
        const int pairs = T * kNUsed;
        const std::string tag = " T " + std::to_string(T);
        Handoff* h[2];
        for (Handoff*& x : h) {
            CK(cudaHostAlloc(reinterpret_cast<void**>(&x), sizeof(Handoff), cudaHostAllocDefault));
            std::memset(static_cast<void*>(x), 0, sizeof(Handoff));
        }
        const float* logits = m.to(randn(static_cast<size_t>(T) * kNExp, rng, 3.f));
        const float* cur = m.to(randn(static_cast<size_t>(T) * kD, rng));
        int8_t* cq = m.n<int8_t>(static_cast<size_t>(T) * kD);
        float* cd = m.n<float>(static_cast<size_t>(T) * kD / 32);
        k_quant<<<static_cast<size_t>(T) * kD / 256, 256>>>(cur, cq, cd, static_cast<size_t>(T) * kD);
        int* ids[2] = {m.n<int>(pairs), m.n<int>(pairs)};
        float* w[2] = {m.n<float>(pairs), m.n<float>(pairs)};
        k_router<<<T, 32>>>(logits, ids[0], w[0]);
        k_hand_post<<<1, 256>>>(ids[0], cq, cd, h[0], T, 7);
        k_router_post<<<1, 256>>>(logits, ids[1], w[1], cq, cd, h[1], T, 7);
        CK(cudaDeviceSynchronize());
        expect_bits("fused router_post: ids" + tag, to_host(ids[1], pairs).data(), to_host(ids[0], pairs).data(),
                    pairs);
        expect_same("fused router_post: weights" + tag, w[1], w[0], pairs);
        expect_bits("fused router_post: posted ids" + tag, h[1]->ids, h[0]->ids, kMaxPairs);
        expect_bits("fused router_post: posted q8_1 values" + tag, h[1]->xq, h[0]->xq, kMaxCols * kD);
        expect_bits("fused router_post: posted q8_1 scales" + tag, h[1]->xd, h[0]->xd, kMaxCols * kD / 32);
        expect_bits("fused router_post: posted" + tag, &h[1]->posted.value, &h[0]->posted.value, 1);

        const float *y0 = m.to(randn(static_cast<size_t>(pairs) * kD, rng)),
                    *sh = m.to(randn(static_cast<size_t>(T) * kD, rng)), *sg = m.to(randn(T, rng)),
                    *inj = m.to(randn(static_cast<size_t>(T) * kHc, rng, 2.f));
        const std::vector<float> out = randn(static_cast<size_t>(pairs) * kD, rng),
                                 R0 = randn(static_cast<size_t>(T) * kDH, rng, 3.f);
        std::vector<const uint8_t*> ptrs(pairs);  // only null or not matters here
        for (int k = 0; k < pairs; ++k) ptrs[k] = k % 3 != 1 ? reinterpret_cast<const uint8_t*>(y0) : nullptr;
        const uint8_t** dptrs = m.to(ptrs);
        for (const bool given_up : {false, true}) {
            const unsigned long long layer = given_up ? 9 : 8, pass = given_up ? 9 : 8;
            float *R[2], *ybuf = m.to(to_host(y0, static_cast<size_t>(pairs) * kD)),
                         *blk = m.n<float>(static_cast<size_t>(T) * kD);
            unsigned long long* idle = m.to(std::vector<unsigned long long>(2, 0));
            for (int i = 0; i < 2; ++i) {
                R[i] = m.to(R0);
                std::copy(out.begin(), out.end(), h[i]->out);
                (given_up ? h[i]->aborted : h[i]->outputs).value = given_up ? pass : layer;
            }
            k_hand_wait<<<1, 1>>>(h[0], layer, pass, idle);
            k_hand_fetch<<<dim3(kD / 256, pairs), 256>>>(h[0], dptrs, ybuf);
            k_moe_reduce<<<dim3(kD / 256, T), 256>>>(ybuf, w[0], sh, sg, blk);
            k_hc_post<<<dim3(kDH / 256, T), 256>>>(R[0], blk, inj);
            k_hand_finish<<<dim3(kD / 256, T), 256>>>(h[1], dptrs, y0, w[0], sh, sg, inj, R[1], layer, pass, idle);
            CK(cudaDeviceSynchronize());
            expect_same((given_up ? "fused hand_finish: R, pass given up" : "fused hand_finish: R") + tag, R[1], R[0],
                        static_cast<size_t>(T) * kDH);
        }
        for (Handoff* x : h) CK(cudaFreeHost(x));
    }
}

// How a wait counts its time: steps as they are, except those no wait can have between two looks. Then a real wait for
// a host that never answers.
static void check_wait_clock() {
    using namespace q4x;
    const auto report = [](const char* what, bool ok, const std::string& text) {
        std::printf("%-52s %s%s\n", what, text.c_str(), ok ? "" : "  FAILED");
        if (!ok) ++g_bad;
    };
    const auto expect = [&](const char* what, const WaitClock& c, uint64_t waited, int64_t longest, uint64_t jumps) {
        const bool ok = c.waited == waited && c.longest == longest && c.jumps == jumps;
        report(what, ok, "waited " + std::to_string(c.waited) + " ns, longest step " + std::to_string(c.longest) +
                         ", " + std::to_string(c.jumps) + " jumps");
    };
    constexpr uint64_t kStart = 1ull << 60, kStep = 5000, kTwoSeconds = 2000000000;
    // 1000 looks, with a jump before the 501st.
    const auto wait = [&](int64_t jump) {
        uint64_t now = kStart;
        WaitClock c(now);
        for (int i = 0; i < 1000; ++i) c.look(now += i == 500 ? static_cast<uint64_t>(jump) : kStep);
        return c;
    };
    const int64_t forwards = kTwoSeconds, backwards = -forwards;
    expect("wait clock: steady looks", wait(kStep), 1000 * kStep, kStep, 0);
    expect("wait clock: a jump of 2 s", wait(forwards), 999 * kStep + kLongestLookNs, forwards, 1);
    expect("wait clock: a jump of 2 s backwards", wait(backwards), 999 * kStep + kLongestLookNs, backwards, 1);
    expect("wait clock: 1 us backwards", wait(-1000), 999 * kStep + 1000, kStep, 1);
    expect("wait clock: 9 ms between two looks", wait(9000000), 999 * kStep + 9000000, 9000000, 0);
    {
        uint64_t now = kStart;
        WaitClock c(now);
        while (c.waited <= kHandWaitNs && now - kStart < kTwoSeconds) c.look(now += kStep);
        expect("wait clock: a second is a second", c, kHandWaitNs + kStep, kStep, 0);
        report("wait clock: and ends the wait", now - kStart == kHandWaitNs + kStep,
               std::to_string(now - kStart) + " ns");
    }

    Pool m;
    Handoff* h = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h), sizeof(Handoff), cudaHostAllocDefault));
    std::memset(static_cast<void*>(h), 0, sizeof(Handoff));
    h->jumps = 3;  // of earlier waits
    unsigned long long* idle = m.to(std::vector<unsigned long long>(2, 0));
    const auto t0 = std::chrono::steady_clock::now();
    k_hand_wait<<<1, 1>>>(h, 7, 5, idle);
    CK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double counted = static_cast<double>(h->idle_ns[1]) * 1e-6;
    char text[200];
    std::snprintf(text, sizeof(text), "%.0f ms, counted %.0f, %llu looks, at most %.3f ms apart, %llu jumps", ms,
                  counted, h->aborted.looks, static_cast<double>(h->aborted.longest_ns) * 1e-6, h->aborted.jumps);
    // What it says of the jumps is what they add up to in the end.
    const bool ended = h->aborted.value == 5 && h->aborted.by == 7 && h->aborted.looks > 10000 &&
                       h->aborted.jumps == h->jumps && h->jumps >= 3;
    report("a wait for nothing ends after 1 s", ended && ms > 990 && ms < 1500 && counted > 1000 && counted < 1100,
           text);
    CK(cudaFreeHost(h));
}

// k_predict: the experts with the highest logits, likeliest first, for every target layer and however many are asked
// for. Nothing depends on its last bits, so the reference is computed in double.
static void check_prediction(std::mt19937& rng) {
    using namespace q4x;
    Pool m;
    Prediction* p = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&p), sizeof(Prediction) * kMaxLookahead, cudaHostAllocDefault));
    const std::vector<float> R0 = randn(static_cast<size_t>(kMaxPredictCols) * kDH, rng, 3.f);
    PredictionTargets targets{};
    std::vector<int> want[kMaxLookahead][kMaxPredictCols];
    for (int d = 0; d < kMaxLookahead; ++d) {
        const std::vector<float> norm = randn(kDH, rng), router = randn(static_cast<size_t>(kNExp) * kD, rng);
        targets.at[d] = {m.to(norm), m.to(router), p + d};
        for (int c = 0; c < kMaxPredictCols; ++c) {
            std::vector<double> x(kD), logits(kNExp);
            const float* Rc = R0.data() + static_cast<size_t>(c) * kDH;
            for (int s = 0; s < kHc; ++s) {
                double ss = 0;
                for (int i = 0; i < kD; ++i) ss += static_cast<double>(Rc[s * kD + i]) * Rc[s * kD + i];
                const double inv = 1 / std::sqrt(ss / kD + 1e-6);
                for (int i = 0; i < kD; ++i) x[i] += inv * Rc[s * kD + i] * norm[s * kD + i] / kHc;
            }
            for (int e = 0; e < kNExp; ++e) {
                for (int i = 0; i < kD; ++i) logits[e] += x[i] * router[static_cast<size_t>(e) * kD + i];
                want[d][c].push_back(e);
            }
            std::sort(want[d][c].begin(), want[d][c].end(), [&](int a, int b) { return logits[a] > logits[b]; });
        }
    }
    float *R = m.to(R0), *logits = m.n<float>(kMaxLookahead * kMaxPredictCols * kNExp);
    int* finished = m.to(std::vector<int>(kPredictStateInts, 0));
    unsigned long long number = 6;
    for (const int T : {1, 4, kMaxPredictCols}) {
        for (const int n : {kNUsed, kNUsed + kMaxLookaheadExtra}) {
            std::memset(static_cast<void*>(p), 0xff, sizeof(Prediction) * kMaxLookahead);
            ++number;
            k_predict<<<dim3(kPredictBlocks, kMaxLookahead, T), 256>>>(R, targets, n, logits, finished, number);
            CK(cudaDeviceSynchronize());
            for (int d = 0; d < kMaxLookahead; ++d) {
                for (int c = 0; c < T; ++c) {
                    expect_bits("prediction T=" + std::to_string(T) + ": ids", p[d].ids + c * n, want[d][c].data(), n);
                }
                const unsigned long long posted = p[d].posted.value;
                expect_bits("prediction T=" + std::to_string(T) + ": posted", &posted, &number, 1);
            }
        }
    }
    CK(cudaFreeHost(p));
}

// The shared expert with NC * 8 routed ones of format `code`, some of them null.
template <int code, int NC>
static void check_fused_experts_nc(const char* name, std::mt19937& rng) {
    using namespace q4x;
    Pool m;
    const int pairs = NC * kNUsed;
    const float* cur = m.to(randn(static_cast<size_t>(NC) * kD, rng));
    int8_t* cq = m.n<int8_t>(static_cast<size_t>(NC) * kD);
    float* cd = m.n<float>(static_cast<size_t>(NC) * kD / 32);
    k_quant<<<static_cast<size_t>(NC) * kD / 256, 256>>>(cur, cq, cd, static_cast<size_t>(NC) * kD);
    const std::vector<float> inp = randn(kD, rng, 0.05f);
    std::vector<uint8_t> inp_bytes(inp.size() * sizeof(float));
    std::memcpy(inp_bytes.data(), inp.data(), inp_bytes.size());
    const uint8_t* W_inp = m.to(inp_bytes);
    const uint8_t* W_gate = m.to(random_quant(kTrunkCode, kFf, kD, rng));
    const uint8_t* W_up = m.to(random_quant(kTrunkCode, kFf, kD, rng));
    const uint8_t* W_down = m.to(random_quant(kTrunkCode, kD, kFf, rng));
    const size_t up_at = (akd::qt_bytes(code, kD) * kFf + 255) / 256 * 256, down_at = 2 * up_at;
    std::vector<const uint8_t*> ptrs(pairs);
    for (int k = 0; k < pairs; ++k) {
        if (k % 3 == 1) continue;
        // Share expert pointers across columns when NC >= 2 to exercise 2-, 3-, and 4-column VRAM deduplication.
        if (NC >= 2 && k >= kNUsed && (k % 2 == 0) && ptrs[k % kNUsed]) {
            ptrs[k] = ptrs[k % kNUsed];
            continue;
        }
        std::vector<uint8_t> w(down_at + akd::qt_bytes(code, kFf) * kD);
        const std::vector<uint8_t> g = random_quant(code, kFf, kD, rng), u = random_quant(code, kFf, kD, rng);
        const std::vector<uint8_t> d = random_quant(code, kD, kFf, rng);
        std::copy(g.begin(), g.end(), w.begin());
        std::copy(u.begin(), u.end(), w.begin() + up_at);
        std::copy(d.begin(), d.end(), w.begin() + down_at);
        ptrs[k] = m.to(w);
    }
    std::vector<VramGroup> hgroups;
    for (int p = 0; p < pairs; ++p) {
        if (!ptrs[p]) continue;
        int found = -1;
        for (int u = 0; u < static_cast<int>(hgroups.size()); ++u) {
            if (hgroups[u].ptr == ptrs[p] && hgroups[u].n < kGroupMaxCols) {
                found = u;
                break;
            }
        }
        if (found >= 0) {
            hgroups[found].pairs[hgroups[found].n++] = static_cast<uint8_t>(p);
        } else {
            hgroups.push_back({ptrs[p], 1, {static_cast<uint8_t>(p)}});
        }
    }
    const int ng = static_cast<int>(hgroups.size());
    if (hgroups.empty()) hgroups.push_back({});
    const uint8_t** dptrs = m.to(ptrs);
    const VramGroup* dgroups = m.to(hgroups);
    const int* dng = m.to(std::vector<int>{ng});
    struct Out {
        float *sg, *gs, *us, *swd, *sh, *eg, *eu, *esd, *y;
        int8_t *swq, *esq;
    } o[2];
    for (Out& x : o) {
        x = {m.n<float>(NC),
             m.n<float>(static_cast<size_t>(NC) * kFf),
             m.n<float>(static_cast<size_t>(NC) * kFf),
             m.n<float>(static_cast<size_t>(NC) * kFf / 32),
             m.n<float>(static_cast<size_t>(NC) * kD),
             m.n<float>(static_cast<size_t>(pairs) * kFf),
             m.n<float>(static_cast<size_t>(pairs) * kFf),
             m.n<float>(static_cast<size_t>(pairs) * kFf / 32),
             m.n<float>(static_cast<size_t>(pairs) * kD),
             m.n<int8_t>(static_cast<size_t>(NC) * kFf),
             m.n<int8_t>(static_cast<size_t>(pairs) * kFf)};
    }
    const Out &a = o[0], &b = o[1];
    k_fgemv<akd::kQtF32, 1><<<dim3(1, NC), 128>>>(W_inp, cur, a.sg, 1, 1, kD, NC);
    k_gemv_s32<1><<<dim3(kFf / kTrunkRows, NC), 128>>>(W_gate, cq, cd, a.gs, kFf, kFf, kD, NC);
    k_gemv_s32<1><<<dim3(kFf / kTrunkRows, NC), 128>>>(W_up, cq, cd, a.us, kFf, kFf, kD, NC);
    k_swiglu<<<dim3(kFf / 256, NC), 256>>>(a.gs, a.us, a.swq, a.swd, kFf);
    k_gemv_s32<1><<<dim3(kD / kTrunkRows, NC), 128>>>(W_down, a.swq, a.swd, a.sh, kD, kD, kFf, NC);
    k_expert_gemv_group<code, 2><<<expert_group_grid(code, 2, kFf, pairs), kExpertGroupThreads>>>(
        dptrs, 0, up_at, kNUsed, cq, cd, a.eg, a.eu, kFf, kD);
    k_swiglu_expert_group<<<dim3(kFf / 256, pairs), 256>>>(dptrs, a.eg, a.eu, a.esq, a.esd);
    k_expert_gemv_group<code, 1><<<expert_group_grid(code, 1, kD, pairs), kExpertGroupThreads>>>(
        dptrs, down_at, 0, 1, a.esq, a.esd, a.y, nullptr, kD, kFf);

    k_experts_in<code, NC><<<kSharedInBlocks + NC * routed_blocks(code, 2, kFf), kFusedThreads>>>(
        cur, cq, cd, W_inp, W_gate, W_up, b.sg, b.gs, b.us, dptrs, dgroups, dng, up_at, b.eg, b.eu);
    k_experts_act<<<dim3(kFf / 256, pairs + NC), 256>>>(b.gs, b.us, b.swq, b.swd, dptrs, b.eg, b.eu, b.esq, b.esd,
                                                        pairs);
    k_experts_down<code, NC><<<kSharedDownBlocks + NC * routed_blocks(code, 1, kD), kFusedThreads>>>(
        W_down, b.swq, b.swd, b.sh, dptrs, dgroups, dng, down_at, b.esq, b.esd, b.y);
    CK(cudaGetLastError());
    const std::string what = std::string("fused experts ") + name + " T " + std::to_string(NC);
    expect_same(what + " shared gate logit", b.sg, a.sg, NC);
    expect_same(what + " shared gate", b.gs, a.gs, static_cast<size_t>(NC) * kFf);
    expect_same(what + " shared up", b.us, a.us, static_cast<size_t>(NC) * kFf);
    expect_same(what + " shared activation values", b.swq, a.swq, static_cast<size_t>(NC) * kFf);
    expect_same(what + " shared activation scales", b.swd, a.swd, static_cast<size_t>(NC) * kFf / 32);
    expect_same(what + " shared output", b.sh, a.sh, static_cast<size_t>(NC) * kD);
    expect_same(what + " gate", b.eg, a.eg, static_cast<size_t>(pairs) * kFf);
    expect_same(what + " up", b.eu, a.eu, static_cast<size_t>(pairs) * kFf);
    expect_same(what + " activation values", b.esq, a.esq, static_cast<size_t>(pairs) * kFf);
    expect_same(what + " activation scales", b.esd, a.esd, static_cast<size_t>(pairs) * kFf / 32);
    expect_same(what + " outputs", b.y, a.y, static_cast<size_t>(pairs) * kD);
}

template <int code>
static void check_fused_experts(const char* name, std::mt19937& rng) {
    check_fused_experts_nc<code, 1>(name, rng);
    check_fused_experts_nc<code, 2>(name, rng);
    check_fused_experts_nc<code, 3>(name, rng);
    check_fused_experts_nc<code, 4>(name, rng);
    check_fused_experts_nc<code, 5>(name, rng);
    check_fused_experts_nc<code, 6>(name, rng);
}

static void check_moe(std::mt19937& rng) {
    const int T = 5;
    // Router: random logits, plus a column with exact ties (lower expert wins) and one with a NaN.
    std::vector<float> logits = randn(static_cast<size_t>(T) * R::kNExp, rng, 2.f);
    for (int e = 0; e < R::kNExp; ++e) logits[3 * R::kNExp + e] = static_cast<float>(e % 7);
    logits[4 * R::kNExp + 17] = NAN;
    {
        float *dl = to_dev(logits), *dw = dev_n<float>(T * R::kNUsed);
        int* di = dev_n<int>(T * R::kNUsed);
        q4x::k_router<<<T, 32>>>(dl, di, dw);
        CK(cudaGetLastError());
        const std::vector<int> ids = to_host(di, T * R::kNUsed);
        const std::vector<float> w = to_host(dw, T * R::kNUsed);
        std::vector<int> wid(ids.size());
        std::vector<float> ww(w.size());
        with_oracle("router", [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::router(logits.data() + c * R::kNExp, wid.data() + c * R::kNUsed, ww.data() + c * R::kNUsed, m);
            }
        });
        expect_bits("router ids (top-8, ties to the lower expert)", ids.data(), wid.data(), ids.size());
        expect_bits("router weights", w.data(), ww.data(), w.size());
        std::vector<int> lid(ids.size());
        std::vector<float> lw(w.size());
        for (int c = 0; c < T; ++c) {
            R::router(logits.data() + c * R::kNExp, lid.data() + c * R::kNUsed, lw.data() + c * R::kNUsed, R::libm());
        }
        expect_bits("router ids vs libm", ids.data(), lid.data(), ids.size());
        // Column 4 (a NaN logit) has no meaningful weights; it is checked bitwise above.
        expect_close("router weights vs libm", w.data(), lw.data(), 4 * R::kNUsed, 1e-5, 0);
        CK(cudaFree(dl));
        CK(cudaFree(dw));
        CK(cudaFree(di));
    }
    // SwiGLU.
    {
        const int n = q4x::kFf;
        const std::vector<float> g = randn(static_cast<size_t>(T) * n, rng, 3.f), u = randn(static_cast<size_t>(T) * n, rng);
        float *dg = to_dev(g), *du = to_dev(u), *dd = dev_n<float>(T * n / 32);
        int8_t* dq = dev_n<int8_t>(T * n);
        q4x::k_swiglu<<<dim3(n / 256, T), 256>>>(dg, du, dq, dd, n);
        CK(cudaGetLastError());
        std::vector<float> y(static_cast<size_t>(T) * n);
        with_oracle("swiglu", [&](const R::Math& m) { R::swiglu(g.data(), u.data(), y.data(), T * n, m); });
        std::vector<int8_t> rq(y.size());
        std::vector<float> rd(y.size() / 32);
        akd::ref::quantize_q8_1_ll(y.data(), rq.data(), rd.data(), static_cast<int>(y.size()), g_rcp.data());
        const std::vector<int8_t> gq = to_host(dq, y.size());
        const std::vector<float> gd = to_host(dd, rd.size());
        expect_bits("swiglu up * silu(gate) q8_1 values", gq.data(), rq.data(), rq.size());
        expect_bits("swiglu up * silu(gate) q8_1 scales", gd.data(), rd.data(), rd.size());
        CK(cudaFree(dg));
        CK(cudaFree(du));
        CK(cudaFree(dd));
        CK(cudaFree(dq));
    }
    // Expert sum + gated shared expert.
    {
        const std::vector<float> ybuf = randn(static_cast<size_t>(T) * R::kNUsed * R::kD, rng);
        std::vector<float> w = randn(static_cast<size_t>(T) * R::kNUsed, rng, 0.1f, 0.125f);
        const std::vector<float> sh = randn(static_cast<size_t>(T) * R::kD, rng), sg = randn(T, rng, 2.f);
        float *dy = to_dev(ybuf), *dw = to_dev(w), *dsh = to_dev(sh), *dsg = to_dev(sg), *dout = dev_n<float>(T * R::kD);
        q4x::k_moe_reduce<<<dim3(R::kD / 256, T), 256>>>(dy, dw, dsh, dsg, dout);
        CK(cudaGetLastError());
        const std::vector<float> out = to_host(dout, T * R::kD);
        std::vector<float> want(out.size());
        with_oracle("moe_reduce", [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::moe_reduce(ybuf.data() + c * R::kNUsed * R::kD, w.data() + c * R::kNUsed, sh.data() + c * R::kD,
                              sg[c], want.data() + c * R::kD, m);
            }
        });
        expect_bits("moe sum (selection order) + sh * sigmoid(sg)", out.data(), want.data(), out.size());
        for (void* p : {static_cast<void*>(dy), static_cast<void*>(dw), static_cast<void*>(dsh),
                        static_cast<void*>(dsg), static_cast<void*>(dout)}) {
            CK(cudaFree(p));
        }
    }
    // End-to-end MoE layer (router F32 GEMV + k_router + k_expert_tiles + k_swiglu_expert + shared expert +
    // k_moe_reduce) vs scalar CPU reference, bitwise.
    {
        const int M = 3;
        const std::vector<float> cur = randn(static_cast<size_t>(M) * R::kD, rng, 1.f);
        const std::vector<float> router_w = randn(static_cast<size_t>(R::kNExp) * R::kD, rng, 0.05f);
        const std::vector<float> sh_gate_w = randn(R::kD, rng, 0.05f);
        const auto make_quant = [&](int code, int rows, int K) { return random_quant(code, rows, K, rng); };
        // Shared expert (Q8_0) + 16 distinct experts (IQ4_XS gate/up, Q5_K down) backing all 256 ids mod 16.
        const std::vector<uint8_t> sh_g = make_quant(akd::kQtQ8_0, q4x::kFf, R::kD);
        const std::vector<uint8_t> sh_u = make_quant(akd::kQtQ8_0, q4x::kFf, R::kD);
        const std::vector<uint8_t> sh_d = make_quant(akd::kQtQ8_0, R::kD, q4x::kFf);
        const size_t sg_sz = akd::qt_bytes(akd::kQtIQ4_XS, R::kD) * q4x::kFf;
        const size_t sd_sz = akd::qt_bytes(akd::kQtQ5_K, q4x::kFf) * R::kD;
        const size_t slot_sz = sg_sz + sg_sz + sd_sz;
        const int n_pool = 16;
        std::vector<uint8_t> pool(static_cast<size_t>(n_pool) * slot_sz);
        for (int s = 0; s < n_pool; ++s) {
            auto eg = make_quant(akd::kQtIQ4_XS, q4x::kFf, R::kD);
            auto eu = make_quant(akd::kQtIQ4_XS, q4x::kFf, R::kD);
            auto ed = make_quant(akd::kQtQ5_K, R::kD, q4x::kFf);
            std::memcpy(pool.data() + s * slot_sz, eg.data(), sg_sz);
            std::memcpy(pool.data() + s * slot_sz + sg_sz, eu.data(), sg_sz);
            std::memcpy(pool.data() + s * slot_sz + 2 * sg_sz, ed.data(), sd_sz);
        }
        // Quantize cur to q8_1 on GPU.
        float *dcur = to_dev(cur), *dcd = dev_n<float>(cur.size() / 32);
        int8_t* dcq = dev_n<int8_t>(cur.size());
        q4x::k_quant<<<static_cast<unsigned>((cur.size() + 255) / 256), 256>>>(dcur, dcq, dcd, cur.size());
        float *drw = to_dev(router_w), *drlog = dev_n<float>(M * R::kNExp), *dwts = dev_n<float>(M * R::kNUsed);
        int* dids = dev_n<int>(M * R::kNUsed);
        q4x::k_fgemv<akd::kQtF32, 4><<<dim3((R::kNExp + 3) / 4, 1), 128>>>(
            reinterpret_cast<const uint8_t*>(drw), dcur, drlog, R::kNExp, R::kNExp, R::kD, M);
        q4x::k_router<<<M, 32>>>(drlog, dids, dwts);
        const std::vector<int> ids = to_host(dids, M * R::kNUsed);
        // Shared expert on GPU.
        float *dsgw = to_dev(sh_gate_w), *dsg = dev_n<float>(M), *dgs = dev_n<float>(M * q4x::kFf),
              *dus = dev_n<float>(M * q4x::kFf), *dswd = dev_n<float>(M * q4x::kFf / 32), *dsh = dev_n<float>(M * R::kD);
        int8_t* dswq = dev_n<int8_t>(M * q4x::kFf);
        uint8_t *dshg = to_dev(sh_g), *dshu = to_dev(sh_u), *dshd = to_dev(sh_d), *dpool = to_dev(pool);
        q4x::k_fgemv<akd::kQtF32, 4><<<dim3(1, 1), 128>>>(reinterpret_cast<const uint8_t*>(dsgw), dcur, dsg, 1, 1, R::kD,
                                                          M);
        q4x::k_gemv_ll<akd::kQtQ8_0, 4><<<dim3(q4x::kFf / 4, 1), 128>>>(dshg, dcq, dcd, dgs, q4x::kFf, q4x::kFf, R::kD,
                                                                        M);
        q4x::k_gemv_ll<akd::kQtQ8_0, 4><<<dim3(q4x::kFf / 4, 1), 128>>>(dshu, dcq, dcd, dus, q4x::kFf, q4x::kFf, R::kD,
                                                                        M);
        q4x::k_swiglu<<<dim3(q4x::kFf / 256, M), 256>>>(dgs, dus, dswq, dswd, q4x::kFf);
        q4x::k_gemv_ll<akd::kQtQ8_0, 4><<<dim3(R::kD / 4, 1), 128>>>(dshd, dswq, dswd, dsh, R::kD, R::kD, q4x::kFf, M);
        // Routed experts in tiles: the uses sorted by expert.
        const int P = M * R::kNUsed;
        std::vector<int> at(P), of_expert(P);
        for (int i = 0; i < P; ++i) at[i] = i;
        std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return ids[a] % n_pool < ids[b] % n_pool; });
        for (int i = 0; i < P; ++i) of_expert[i] = ids[at[i]] % n_pool;
        float *dybuf = dev_n<float>(P * R::kD), *deg = dev_n<float>(P * q4x::kFf), *deu = dev_n<float>(P * q4x::kFf),
              *desd = dev_n<float>(P * q4x::kFf / 32), *dout = dev_n<float>(M * R::kD);
        int8_t* desq = dev_n<int8_t>(P * q4x::kFf);
        expert_tiles<akd::kQtIQ4_XS, 8, 8, q4x::kGateUp>(of_expert, at, dpool, slot_sz, 0, sg_sz, dcq, dcd, deg, deu,
                                                         q4x::kFf);
        q4x::k_swiglu_expert<<<dim3(q4x::kFf / 256, P), 256>>>(deg, deu, desq, desd, q4x::kFf);
        expert_tiles<akd::kQtQ5_K, 8, 8, q4x::kDown>(of_expert, at, dpool, slot_sz, 2 * sg_sz, 0, desq, desd, dybuf,
                                                     nullptr, R::kD);
        q4x::k_moe_reduce<<<dim3(R::kD / 256, M), 256>>>(dybuf, dwts, dsh, dsg, dout);
        CK(cudaGetLastError());
        const std::vector<float> got = to_host(dout, M * R::kD);

        // CPU reference of the whole MoE layer.
        std::vector<float> want(M * R::kD);
        with_oracle("moe_layer", [&](const R::Math& m) {
            for (int c = 0; c < M; ++c) {
                const float* xc = cur.data() + c * R::kD;
                std::vector<int8_t> cq(R::kD);
                std::vector<float> cd(R::kD / 32);
                akd::ref::quantize_q8_1_ll(xc, cq.data(), cd.data(), R::kD, g_rcp.data());
                std::vector<float> rlog(R::kNExp);
                for (int r = 0; r < R::kNExp; ++r) {
                    rlog[r] = akd::ref::fgemv_dot(akd::kQtF32, reinterpret_cast<const uint8_t*>(router_w.data() + r * R::kD),
                                                  xc, R::kD);
                }
                int rids[R::kNUsed];
                float rw[R::kNUsed];
                R::router(rlog.data(), rids, rw, m);
                // Shared expert
                const float sg = akd::ref::fgemv_dot(akd::kQtF32, reinterpret_cast<const uint8_t*>(sh_gate_w.data()), xc, R::kD);
                std::vector<float> gs(q4x::kFf), us(q4x::kFf), sw(q4x::kFf), sh(R::kD);
                const size_t q8_rb = akd::qt_bytes(akd::kQtQ8_0, R::kD);
                const size_t q8_ff = akd::qt_bytes(akd::kQtQ8_0, q4x::kFf);
                for (int r = 0; r < q4x::kFf; ++r) {
                    gs[r] = akd::ref::qgemv_ll_dot(akd::kQtQ8_0, sh_g.data() + r * q8_rb, cq.data(), cd.data(), R::kD);
                    us[r] = akd::ref::qgemv_ll_dot(akd::kQtQ8_0, sh_u.data() + r * q8_rb, cq.data(), cd.data(), R::kD);
                }
                R::swiglu(gs.data(), us.data(), sw.data(), q4x::kFf, m);
                std::vector<int8_t> swq(q4x::kFf);
                std::vector<float> swd(q4x::kFf / 32);
                akd::ref::quantize_q8_1_ll(sw.data(), swq.data(), swd.data(), q4x::kFf, g_rcp.data());
                for (int r = 0; r < R::kD; ++r) {
                    sh[r] = akd::ref::qgemv_ll_dot(akd::kQtQ8_0, sh_d.data() + r * q8_ff, swq.data(), swd.data(), q4x::kFf);
                }
                // 8 routed experts
                std::vector<float> ybuf(R::kNUsed * R::kD);
                const size_t iq4_rb = akd::qt_bytes(akd::kQtIQ4_XS, R::kD);
                const size_t q5_rb = akd::qt_bytes(akd::kQtQ5_K, q4x::kFf);
                for (int k = 0; k < R::kNUsed; ++k) {
                    const uint8_t* ep = pool.data() + (rids[k] % n_pool) * slot_sz;
                    for (int r = 0; r < q4x::kFf; ++r) {
                        gs[r] = akd::ref::qgemv_ll_dot(akd::kQtIQ4_XS, ep + r * iq4_rb, cq.data(), cd.data(), R::kD);
                        us[r] = akd::ref::qgemv_ll_dot(akd::kQtIQ4_XS, ep + sg_sz + r * iq4_rb, cq.data(), cd.data(), R::kD);
                    }
                    hyperburn::cpu::expert_swiglu_quant(hyperburn::cpu::Isa::Scalar, gs.data(), us.data(), swq.data(),
                                                      swd.data(), q4x::kFf);
                    for (int r = 0; r < R::kD; ++r) {
                        ybuf[k * R::kD + r] = akd::ref::qgemv_ll_dot(akd::kQtQ5_K, ep + 2 * sg_sz + r * q5_rb, swq.data(),
                                                                    swd.data(), q4x::kFf);
                    }
                }
                R::moe_reduce(ybuf.data(), rw, sh.data(), sg, want.data() + c * R::kD, m);
            }
        });
        expect_bits("moe layer end-to-end (indirection table)", got.data(), want.data(), got.size());
        for (void* p : {static_cast<void*>(dcur), static_cast<void*>(dcd), static_cast<void*>(dcq),
                        static_cast<void*>(drw), static_cast<void*>(drlog), static_cast<void*>(dwts),
                        static_cast<void*>(dids), static_cast<void*>(dsgw), static_cast<void*>(dsg),
                        static_cast<void*>(dgs), static_cast<void*>(dus), static_cast<void*>(dswd),
                        static_cast<void*>(dsh), static_cast<void*>(dswq), static_cast<void*>(dshg),
                        static_cast<void*>(dshu), static_cast<void*>(dshd), static_cast<void*>(dpool),
                        static_cast<void*>(dybuf), static_cast<void*>(deg), static_cast<void*>(deu),
                        static_cast<void*>(desd), static_cast<void*>(dout), static_cast<void*>(desq)}) {
            CK(cudaFree(p));
        }
    }
}

// ---- 7. PLE (§3.6): IQ4_NL & Q8_0 row dequant, gate + grouped norms, dilated conv + residual add.

static void check_ple(std::mt19937& rng) {
    const int T = 11;  // exercises full 9-token dilated history + chunk split
    const float eps = 1e-6f;
    // Row dequant: IQ4_NL (Q4_K_M) and Q8_0 (Q6_K).
    for (int code : {akd::kQtIQ4_NL, akd::kQtQ8_0}) {
        const size_t rb = akd::qt_bytes(code, R::kPleHeadDim);
        const size_t n_rows = static_cast<size_t>(T) * R::kPleHeads;
        std::vector<uint8_t> raw(n_rows * rb);
        std::uniform_int_distribution<int> byte(0, 255);
        for (auto& b : raw) b = static_cast<uint8_t>(byte(rng));
        const size_t bb = akd::qt_block_bytes(code);
        for (size_t blk = 0; blk < raw.size() / bb; ++blk) {
            const __half d = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -8 - byte(rng) % 6));
            std::memcpy(&raw[blk * bb], &d, 2);
        }
        uint8_t* draw = to_dev(raw);
        float* de = dev_n<float>(static_cast<size_t>(T) * R::kPleDim);
        if (code == akd::kQtIQ4_NL) {
            q4x::k_ple_dequant<akd::kQtIQ4_NL><<<dim3(R::kPleHeads, T), R::kPleHeadDim>>>(draw, rb, de);
        } else {
            q4x::k_ple_dequant<akd::kQtQ8_0><<<dim3(R::kPleHeads, T), R::kPleHeadDim>>>(draw, rb, de);
        }
        CK(cudaGetLastError());
        const std::vector<float> got = to_host(de, static_cast<size_t>(T) * R::kPleDim);
        std::vector<float> want(got.size());
        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* row = raw.data() + r * rb;
            if (code == akd::kQtIQ4_NL) {
                akd::ref::dequant_row(akd::kQtIQ4_NL, row, want.data() + r * R::kPleHeadDim, R::kPleHeadDim);
            } else {
                for (int i = 0; i < R::kPleHeadDim; ++i) {
                    const uint8_t* blk = row + (i >> 5) * 34;
                    __half dh;
                    std::memcpy(&dh, blk, 2);
                    want[r * R::kPleHeadDim + i] =
                        __half2float(dh) * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
                }
            }
        }
        expect_bits(code == akd::kQtIQ4_NL ? "ple dequant IQ4_NL (16 heads)" : "ple dequant Q8_0 (16 heads)",
                    got.data(), want.data(), got.size());
        CK(cudaFree(draw));
        CK(cudaFree(de));
    }
    // Gate + grouped norms.
    const std::vector<float> key = randn(static_cast<size_t>(T) * R::kDH, rng, 2.f);
    const std::vector<float> val = randn(static_cast<size_t>(T) * R::kD, rng, 1.5f);
    const std::vector<float> R0 = randn(static_cast<size_t>(T) * R::kDH, rng, 2.f);
    const std::vector<float> nk = randn(R::kDH, rng, 0.2f, 1.f);
    const std::vector<float> nq = randn(R::kDH, rng, 0.2f, 1.f);
    const std::vector<float> nc = randn(R::kDH, rng, 0.2f, 1.f);
    std::vector<float> gv_gpu, nv_gpu;
    {
        float *dk = to_dev(key), *dv = to_dev(val), *dR = to_dev(R0);
        float *dnk = to_dev(nk), *dnq = to_dev(nq), *dnc = to_dev(nc);
        float *dgv = dev_n<float>(R0.size()), *dnv = dev_n<float>(R0.size());
        q4x::k_ple_gate_norm<<<dim3(R::kHc, T), 256>>>(dk, dv, dR, dnk, dnq, dnc, dgv, dnv, eps,
                                                       1.0f / std::sqrt(static_cast<float>(R::kD)));
        CK(cudaGetLastError());
        gv_gpu = to_host(dgv, R0.size());
        nv_gpu = to_host(dnv, R0.size());
        std::vector<float> wgv(R0.size()), wnv(R0.size());
        for (int c = 0; c < T; ++c) {
            R::ple_gate_norm(key.data() + c * R::kDH, val.data() + c * R::kD, R0.data() + c * R::kDH, nk.data(),
                             nq.data(), nc.data(), wgv.data() + c * R::kDH, wnv.data() + c * R::kDH, eps, R::libm());
        }
        expect_close("ple gate_norm gv", gv_gpu.data(), wgv.data(), gv_gpu.size(), 1e-5, 1e-3);
        expect_close("ple gate_norm nv", nv_gpu.data(), wnv.data(), nv_gpu.size(), 1e-5, 1e-3);
        for (void* p : {static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dR), static_cast<void*>(dnk),
                        static_cast<void*>(dnq), static_cast<void*>(dnc), static_cast<void*>(dgv),
                        static_cast<void*>(dnv)}) {
            CK(cudaFree(p));
        }
    }
    // Dilated depthwise conv (dilation 3, 9-token history) + silu + residual add, plus chunk-split bit identity.
    {
        const std::vector<float> st0 = randn(static_cast<size_t>(R::kPleHist) * R::kDH, rng, 1.5f);
        const std::vector<float> wf_raw = randn(static_cast<size_t>(R::kDH) * 4, rng, 0.5f);
        std::vector<__half> wh(wf_raw.size());
        std::vector<float> wf(wf_raw.size());
        for (size_t i = 0; i < wf_raw.size(); ++i) {
            wh[i] = __float2half(wf_raw[i]);
            wf[i] = __half2float(wh[i]);
        }
        float *dnv = to_dev(nv_gpu), *dgv = to_dev(gv_gpu), *dst = to_dev(st0), *dR = to_dev(R0);
        __half* dw = to_dev(wh);
        q4x::k_ple_conv_add<<<R::kDH / 128, 128>>>(dnv, dgv, dst, dw, dR, T, nullptr, 0, false);
        CK(cudaGetLastError());
        const std::vector<float> got_R = to_host(dR, R0.size());
        const std::vector<float> got_st = to_host(dst, st0.size());
        std::vector<float> want_R, want_st;
        with_oracle("ple_conv_add", [&](const R::Math& m) {
            want_R = R0;
            want_st = st0;
            R::ple_conv_add(nv_gpu.data(), gv_gpu.data(), want_st.data(), wf.data(), want_R.data(), T, m);
        });
        expect_bits("ple dilated conv + silu + residual add", got_R.data(), want_R.data(), got_R.size());
        expect_bits("ple conv state (9 tokens)", got_st.data(), want_st.data(), got_st.size());
        // Split T = 4 + 7: must equal single-shot T = 11 bit for bit.
        float *dst2 = to_dev(st0), *dR2 = to_dev(R0);
        q4x::k_ple_conv_add<<<R::kDH / 128, 128>>>(dnv, dgv, dst2, dw, dR2, 4, nullptr, 0, false);
        q4x::k_ple_conv_add<<<R::kDH / 128, 128>>>(dnv + 4 * R::kDH, dgv + 4 * R::kDH, dst2, dw, dR2 + 4 * R::kDH,
                                                   T - 4, nullptr, 0, false);
        CK(cudaGetLastError());
        const std::vector<float> got_R2 = to_host(dR2, R0.size());
        const std::vector<float> got_st2 = to_host(dst2, st0.size());
        expect_bits("ple conv chunk split (4 + 7 vs 11)", got_R2.data(), got_R.data(), got_R.size());
        expect_bits("ple conv state chunk split", got_st2.data(), got_st.data(), got_st.size());
        for (void* p : {static_cast<void*>(dnv), static_cast<void*>(dgv), static_cast<void*>(dst),
                        static_cast<void*>(dR), static_cast<void*>(dw), static_cast<void*>(dst2),
                        static_cast<void*>(dR2)}) {
            CK(cudaFree(p));
        }
    }
}

// ---- 8. QSA sparse attention indexer (§3.8): raw store, pooling, q prep, scoring, top-512 with forced ties,
//         and sparse attention at sequence lengths 2050, 2051, 2052, 2053, 2054 and 3000.

static void check_qsa(std::mt19937& rng) {
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1e7f, -2.0f / static_cast<float>(R::kNRot));
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(R::kIdxHd));
    const int max_len = 3000;
    const int max_blocks = max_len / R::kIdxPool;  // 750

    // 1. Raw store + pooling (single-shot vs chunked with boundaries inside blocks) + vs CPU ref.
    const std::vector<float> kraw = randn(static_cast<size_t>(max_len) * R::kIdxHd, rng, 1.f);
    const std::vector<float> k_norm = randn(R::kIdxHd, rng, 0.3f, 1.f);
    const std::vector<float> q_norm = randn(R::kIdxHd, rng, 0.3f, 1.f);
    float *dkraw = to_dev(kraw), *dkn = to_dev(k_norm), *dqn = to_dev(q_norm);
    __half* draw1 = dev_n<__half>(static_cast<size_t>(max_len) * R::kIdxHd);
    __half* dpool1 = dev_n<__half>(static_cast<size_t>(max_blocks) * R::kIdxHd);
    __half* draw2 = dev_n<__half>(static_cast<size_t>(max_len) * R::kIdxHd);
    __half* dpool2 = dev_n<__half>(static_cast<size_t>(max_blocks) * R::kIdxHd);

    q4x::k_idx_store_raw<<<static_cast<unsigned>((kraw.size() + 255) / 256), 256>>>(dkraw, draw1, 0, max_len);
    q4x::k_idx_pool<<<(max_blocks + 3) / 4, 128>>>(draw1, dkn, dpool1, 0, max_blocks, eps, theta_scale);
    // Chunked with size 130 (not a multiple of 4: splits inside blocks!).
    for (int p = 0; p < max_len; p += 130) {
        const int n = std::min(130, max_len - p);
        q4x::k_idx_store_raw<<<static_cast<unsigned>((static_cast<size_t>(n) * R::kIdxHd + 255) / 256), 256>>>(
            dkraw + static_cast<size_t>(p) * R::kIdxHd, draw2, p, n);
        const int b0 = p / R::kIdxPool, b1 = (p + n) / R::kIdxPool;
        if (b1 > b0) {
            q4x::k_idx_pool<<<(b1 - b0 + 3) / 4, 128>>>(draw2, dkn, dpool2, b0, b1 - b0, eps, theta_scale);
        }
    }
    CK(cudaGetLastError());
    const std::vector<__half> pool1_h = to_host(dpool1, static_cast<size_t>(max_blocks) * R::kIdxHd);
    const std::vector<__half> pool2_h = to_host(dpool2, static_cast<size_t>(max_blocks) * R::kIdxHd);
    expect_bits("qsa pool chunked (130) vs single-shot", reinterpret_cast<const uint16_t*>(pool2_h.data()),
                reinterpret_cast<const uint16_t*>(pool1_h.data()), pool1_h.size());

    // Compare pooled keys against CPU ref (first 16 blocks + last 4 blocks).
    const std::vector<__half> raw1_h = to_host(draw1, static_cast<size_t>(max_len) * R::kIdxHd);
    std::vector<float> pool1_f(pool1_h.size());
    for (size_t i = 0; i < pool1_h.size(); ++i) pool1_f[i] = __half2float(pool1_h[i]);
    double worst_pool = 0.0;
    for (int b : {0, 1, 2, 3, 17, 511, 512, 749}) {
        float raw4[4 * R::kIdxHd];
        for (int i = 0; i < 4 * R::kIdxHd; ++i) {
            raw4[i] = __half2float(raw1_h[static_cast<size_t>(b) * 4 * R::kIdxHd + i]);
        }
        float want_p[R::kIdxHd];
        with_oracle("qsa_pool", [&](const R::Math& m) { R::idx_pool(raw4, k_norm.data(), b, eps, theta_scale, want_p, m); });
        for (int d = 0; d < R::kIdxHd; ++d) {
            const double got = pool1_f[static_cast<size_t>(b) * R::kIdxHd + d];
            const double err = std::fabs(got - want_p[d]) / std::max<double>(1.0, std::fabs(want_p[d]));
            if (err > worst_pool) worst_pool = err;
        }
    }
    const bool ok_pool = worst_pool <= 1e-3;
    std::printf("%-52s max rel err %.3g (tol 1e-3, fp16): %s\n", "qsa pool keys (mean -> norm -> RoPE @ 4b)",
                worst_pool, ok_pool ? "ok" : "FAIL");
    g_bad += !ok_pool;

    // 2. Top-k with forced ties (including ties at 0 and ties straddling the 512th slot) at n_vis = 513, 514, 750.
    {
        const int test_vis[] = {513, 514, 750};
        for (int n_vis : test_vis) {
            std::vector<float> sc(static_cast<size_t>(n_vis), 0.0f);
            for (int b = 0; b < n_vis; ++b) {
                if (b % 5 == 0) sc[b] = 1.5f;         // high tie group
                else if (b % 3 == 0) sc[b] = 0.25f;   // mid tie group straddling rank 512
                else sc[b] = 0.0f;                    // zero tie group (from ReLU)
            }
            const int rank = n_vis * R::kIdxPool - 1;
            float* dsc = to_dev(sc);
            int* dsel = dev_n<int>(R::kIdxTopBlocks);
            q4x::k_idx_topk<<<1, q4x::kIdxTopBlocks>>>(dsc, n_vis, dsel, rank);
            CK(cudaGetLastError());
            const std::vector<int> got_sel = to_host(dsel, R::kIdxTopBlocks);
            std::vector<int> want_sel(R::kIdxTopBlocks);
            R::idx_topk(sc.data(), n_vis, want_sel.data());
            char label[64];
            std::snprintf(label, sizeof(label), "qsa top-512 forced ties (n_vis=%d)", n_vis);
            expect_bits(label, got_sel.data(), want_sel.data(), R::kIdxTopBlocks);
            CK(cudaFree(dsc));
            CK(cudaFree(dsel));
        }
    }

    // 3. Full QSA scoring + top-k + sparse attention at sequence lengths 2050, 2051, 2052, 2053, 2054, 3000.
    //    (ranks 2049 [dense], 2050 [dense], 2051 [513 blocks, tail 0], 2052 [tail 1], 2053 [tail 2], 2999 [750 blocks, tail 0]).
    {
        const std::vector<float> kf_src = randn(static_cast<size_t>(max_len) * R::kHkv * R::kHd, rng, 0.5f);
        const std::vector<float> vf_src = randn(static_cast<size_t>(max_len) * R::kHkv * R::kHd, rng, 0.5f);
        std::vector<__half> kh(kf_src.size()), vh(vf_src.size());
        std::vector<float> kf(kf_src.size()), vf(vf_src.size());
        for (size_t i = 0; i < kf_src.size(); ++i) {
            kh[i] = __float2half(kf_src[i]);
            vh[i] = __float2half(vf_src[i]);
            kf[i] = __half2float(kh[i]);
            vf[i] = __half2float(vh[i]);
        }
        __half *dkc = to_dev(kh), *dvc = to_dev(vh);
        const int test_lens[] = {2050, 2051, 2052, 2053, 2054, 3000};
        for (int seq_len : test_lens) {
            const int rank = seq_len - 1;
            const int n_vis = seq_len / R::kIdxPool;
            const std::vector<float> q = randn(R::kHq * R::kHd, rng, 0.5f);
            const std::vector<float> qg = randn(R::kHq * 2 * R::kHd, rng, 1.f);
            float *dq = to_dev(q), *dqg = to_dev(qg), *dy = dev_n<float>(R::kHq * R::kHd);
            std::vector<float> want(R::kHq * R::kHd);
            if (n_vis <= R::kIdxTopBlocks) {
                // Dense boundary (seq_len 2050 -> rank 2049, 512 blocks + tail 2; seq_len 2051 -> rank 2050, 512 blocks + tail 3).
                q4x::k_attn<<<dim3(R::kHq / q4x::kAttnNr, 1), 256>>>(dq, dkc, dvc, dqg, dy, rank);
                CK(cudaGetLastError());
                R::attn(q.data(), kf.data(), vf.data(), qg.data(), seq_len, want.data(), R::libm());
            } else {
                const std::vector<float> iq_in = randn(R::kIdxHq * R::kIdxHd, rng, 1.f);
                float* diq = to_dev(iq_in);
                q4x::k_idx_q_prep<<<dim3(R::kIdxHq, 1), 32>>>(diq, dqn, rank, eps, theta_scale);
                float* dsc = dev_n<float>(n_vis);
                int* dsel = dev_n<int>(R::kIdxTopBlocks);
                q4x::launch_idx_score(diq, dpool1, dsc, n_vis, rank, 1, inv_sqrt_hd, 0);
                q4x::k_idx_topk<<<1, q4x::kIdxTopBlocks>>>(dsc, n_vis, dsel, rank);
                q4x::k_attn_columns<true><<<dim3(R::kHkv, 1), 256>>>(dq, dkc, dvc, dqg, dsel, dy, rank);
                CK(cudaGetLastError());

                // Check scoring & top-k against CPU ref.
                const std::vector<float> got_iq = to_host(diq, R::kIdxHq * R::kIdxHd);
                const std::vector<float> got_sc = to_host(dsc, n_vis);
                const std::vector<int> got_sel = to_host(dsel, R::kIdxTopBlocks);
                std::vector<float> ref_iq(R::kIdxHq * R::kIdxHd);
                with_oracle("qsa_q_prep", [&](const R::Math& m) {
                    R::idx_q_prep(iq_in.data(), q_norm.data(), rank, eps, theta_scale, ref_iq.data(), m);
                });
                char lq[64], ls[64], lt[64];
                std::snprintf(lq, sizeof(lq), "qsa q_prep (len=%d)", seq_len);
                expect_close(lq, got_iq.data(), ref_iq.data(), ref_iq.size(), 1e-5, 1.0);
                std::vector<float> ref_sc(n_vis);
                R::idx_score(got_iq.data(), pool1_f.data(), n_vis, ref_sc.data());
                std::snprintf(ls, sizeof(ls), "qsa score (len=%d, n_vis=%d)", seq_len, n_vis);
                expect_close(ls, got_sc.data(), ref_sc.data(), n_vis, 1e-5, 1e-2);
                std::vector<int> ref_sel(R::kIdxTopBlocks);
                R::idx_topk(got_sc.data(), n_vis, ref_sel.data());
                std::snprintf(lt, sizeof(lt), "qsa top-512 (len=%d, n_vis=%d)", seq_len, n_vis);
                expect_bits(lt, got_sel.data(), ref_sel.data(), R::kIdxTopBlocks);

                R::attn_sparse(q.data(), kf.data(), vf.data(), qg.data(), got_sel.data(), rank, want.data(), R::libm());
                CK(cudaFree(diq));
                CK(cudaFree(dsc));
                CK(cudaFree(dsel));
            }
            const std::vector<float> got_y = to_host(dy, R::kHq * R::kHd);
            char la[64];
            std::snprintf(la, sizeof(la), "qsa attn (len=%d, tail=%d)", seq_len, seq_len % R::kIdxPool);
            expect_close(la, got_y.data(), want.data(), want.size(), 1e-5, 1e-2);
            CK(cudaFree(dq));
            CK(cudaFree(dqg));
            CK(cudaFree(dy));
        }
        CK(cudaFree(dkc));
        CK(cudaFree(dvc));
    }

    for (void* p : {static_cast<void*>(dkraw), static_cast<void*>(dkn), static_cast<void*>(dqn),
                    static_cast<void*>(draw1), static_cast<void*>(dpool1), static_cast<void*>(draw2),
                    static_cast<void*>(dpool2)}) {
        CK(cudaFree(p));
    }
}

// ---- The tiles of qgemm_ll.cuh against the GEMVs of qgemv.cuh, bitwise.

constexpr int kGemmMaxCols = 2048;
constexpr int kGemmMaxK = 8192;

// rows x K weights whose bytes are extremes, the same ones in all of a block: the largest sums of products a format can
// give, and with them the largest integers the kernels turn into floats.
static std::vector<uint8_t> extreme_quant(int code, int rows, int K, std::mt19937& rng) {
    std::vector<uint8_t> buf = random_quant(code, rows, K, rng);
    const size_t bb = akd::qt_block_bytes(code);
    const uint8_t bytes[] = {0x00, 0xff, 0x80, 0x7f};
    // Block layouts: qtypes.h. [s0, s1) are the scales; before s0 and at Q6_K's end are the float ones.
    const size_t s0 = code == akd::kQtQ6_K ? 192 : (code == akd::kQtQ4_K || code == akd::kQtQ5_K) ? 4 : 2;
    const size_t s1 = code == akd::kQtQ6_K ? 208 : code == akd::kQtQ8_0 ? 2 : code == akd::kQtIQ4_XS ? 8 : 16;
    const size_t q0 = code == akd::kQtQ6_K ? 0 : s1, q1 = code == akd::kQtQ6_K ? s0 : bb;
    for (size_t at = 0; at < buf.size(); at += bb) {
        std::memset(&buf[at + s0], bytes[rng() % 4], s1 - s0);
        std::memset(&buf[at + q0], bytes[rng() % 4], q1 - q0);
    }
    return buf;
}

// rows x K random float weights.
static std::vector<uint8_t> random_float_weights(int code, int rows, int K, std::mt19937& rng) {
    const std::vector<float> v = randn(static_cast<size_t>(rows) * K, rng, 0.1f);
    std::vector<uint8_t> buf(v.size() * akd::qt_block_bytes(code));
    for (size_t i = 0; i < v.size(); ++i) {
        const char* f = reinterpret_cast<const char*>(&v[i]);
        if (code == akd::kQtF32) std::memcpy(&buf[4 * i], f, 4);
        if (code == akd::kQtBF16) std::memcpy(&buf[2 * i], f + 2, 2);
    }
    return buf;
}

static __global__ void k_count_diff(const uint32_t* a, const uint32_t* b, size_t n, unsigned* count) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) atomicAdd(count, 1u);
    }
}

// Activations of kGemmMaxCols columns of kGemmMaxK values, read as columns of any K, and the outputs.
struct GemmBufs {
    int8_t* xq;
    float *xd, *x, *y, *want;
    unsigned* count;
};

// Many numbers of columns and rows, with tiles of R x C. Compares the whole of y, so that nothing may be written past
// the last row or column either.
template <int code, int R, int C, int K>
static void check_gemm_tile(const std::string& what, const uint8_t* W, int max_rows, const GemmBufs& b) {
    constexpr bool is_float = code == akd::kQtF32 || code == akd::kQtBF16;
    unsigned bad = 0;
    size_t values = 0;
    for (const int rows : {1, 7, 16, max_rows}) {
        for (const int ncols : {1, 2, 3, 7, 8, 9, 16, 31, 1000, 1024, kGemmMaxCols}) {
            if (!akd::qgemm_ll_fits(R, C, rows, ncols)) continue;
            const int stride = rows + 3;
            const size_t n = static_cast<size_t>(ncols + 1) * stride;
            const dim3 grid = akd::qgemm_ll_grid(C, rows, K, ncols);
            const int threads = akd::qgemm_ll_threads(R);
            const auto compare = [&] {
                k_count_diff<<<256, 256>>>(reinterpret_cast<const uint32_t*>(b.y),
                                           reinterpret_cast<const uint32_t*>(b.want), n, b.count);
                values += n;
            };
            CK(cudaMemset(b.want, 0xff, n * sizeof(float)));
            CK(cudaMemset(b.y, 0xff, n * sizeof(float)));
            if constexpr (is_float) {
                q4x::k_fgemv<code, 8><<<dim3((rows + 3) / 4, (ncols + 7) / 8), 128>>>(W, b.x, b.want, stride, rows, K,
                                                                                     ncols);
                akd::k_fgemm<code, R, C, K><<<grid, threads>>>(W, b.x, b.y, stride, rows, ncols);
                compare();
            } else {
                const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
                q4x::k_gemv_ll<code, 8><<<dim3((rows + per_block - 1) / per_block, (ncols + 7) / 8), 128>>>(
                    W, b.xq, b.xd, b.want, stride, rows, K, ncols);
                akd::k_qgemm_ll<code, R, C, K><<<grid, threads>>>(W, b.xq, b.xd, b.y, stride, rows, ncols);
                compare();
            }
            CK(cudaGetLastError());
        }
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&bad, b.count, sizeof(bad), cudaMemcpyDeviceToHost));
    CK(cudaMemset(b.count, 0, sizeof(bad)));
    const std::string line = what + " K " + std::to_string(K) + " tile " + std::to_string(R) + "x" + std::to_string(C);
    std::printf("%-52s %8zu values, bitwise: %u mismatches\n", line.c_str(), values, bad);
    g_bad += bad;
}

// WR x WC: the wide tiles.
template <int code, int K, int WC = (K <= 512 ? 16 : 8), int WR = 128 / WC>
static void check_gemm_K(const std::string& what, const GemmBufs& random, const GemmBufs& extreme, std::mt19937& rng) {
    constexpr bool is_float = code == akd::kQtF32 || code == akd::kQtBF16;
    // Rows that leave a block and a tile of it unfinished.
    const int max_rows = akd::qgemm_ll_rows_per_block(K) + 21;
    const auto check = [&](const std::string& of, const std::vector<uint8_t>& weights, const GemmBufs& b) {
        uint8_t* W = to_dev(weights);
        check_gemm_tile<code, 2, 4, K>(of, W, max_rows, b);
        check_gemm_tile<code, 8, 4, K>(of, W, max_rows, b);
        check_gemm_tile<code, WR, WC, K>(of, W, max_rows, b);
        CK(cudaFree(W));
    };
    if constexpr (is_float) {
        check(what, random_float_weights(code, max_rows, K, rng), random);
    } else {
        check(what, random_quant(code, max_rows, K, rng), random);
        check(what + " extremes", extreme_quant(code, max_rows, K, rng), extreme);
    }
}

template <int code>
static void check_gemm(const char* name, const GemmBufs& random, const GemmBufs& extreme, std::mt19937& rng) {
    const std::string what = std::string("gemm ") + name;
    check_gemm_K<code, 256>(what, random, extreme, rng);
    check_gemm_K<code, 512>(what, random, extreme, rng);
    check_gemm_K<code, 2048>(what, random, extreme, rng);
    check_gemm_K<code, 4096>(what, random, extreme, rng);
    check_gemm_K<code, 8192>(what, random, extreme, rng);
}

static void check_gemms(std::mt19937& rng) {
    const size_t n = static_cast<size_t>(kGemmMaxCols) * kGemmMaxK;
    std::vector<int8_t> q(n), qe(n);
    std::vector<float> d(n / 32), de(n / 32);
    std::uniform_int_distribution<int> value(-127, 127);
    const auto scale = [&] {
        return std::ldexp(1.f + static_cast<float>(rng() % 1024) / 1024.f, -8 + static_cast<int>(rng() % 6));
    };
    // Scales are fp16 values: zero, subnormal ones and the largest.
    const float edges[] = {0.f, std::ldexp(1.f, -24), std::ldexp(3.f, -24), std::ldexp(1023.f, -24), 65504.f};
    for (size_t i = 0; i < n; i += 32) {
        // A block of zeros has the scale 0. Extremes: blocks of one sign, and blocks of both.
        const bool zero = rng() % 16 == 0;
        const int kind = static_cast<int>(rng() % 4);
        for (size_t j = i; j < i + 32; ++j) {
            q[j] = static_cast<int8_t>(zero ? 0 : value(rng));
            qe[j] = kind == 0 ? 127 : kind == 1 ? -127 : rng() % 2 ? 127 : -127;
        }
        d[i / 32] = zero ? 0.f : scale();
        de[i / 32] = rng() % 2 ? edges[rng() % 5] : scale();
    }
    const size_t ny = static_cast<size_t>(kGemmMaxCols + 1) * 256;
    unsigned* count = to_dev(std::vector<unsigned>{0});
    float *y = dev_n<float>(ny), *want = dev_n<float>(ny);
    const GemmBufs random = {to_dev(q), to_dev(d), to_dev(randn(n, rng)), y, want, count};
    const GemmBufs extreme = {to_dev(qe), to_dev(de), nullptr, y, want, count};
    check_gemm<akd::kQtQ8_0>("Q8_0", random, extreme, rng);
    check_gemm<akd::kQtQ4_K>("Q4_K", random, extreme, rng);
    check_gemm<akd::kQtQ5_K>("Q5_K", random, extreme, rng);
    check_gemm<akd::kQtQ6_K>("Q6_K", random, extreme, rng);
    check_gemm<akd::kQtIQ4_XS>("IQ4_XS", random, extreme, rng);
    check_gemm<akd::kQtF32>("F32", random, extreme, rng);
    check_gemm<akd::kQtBF16>("BF16", random, extreme, rng);
    for (void* p : {static_cast<void*>(y), static_cast<void*>(want), static_cast<void*>(count),
                    static_cast<void*>(random.xq), static_cast<void*>(random.xd), static_cast<void*>(random.x),
                    static_cast<void*>(extreme.xq), static_cast<void*>(extreme.xd)}) {
        CK(cudaFree(p));
    }
}

// ---- Rounds: the kernels of the recurrent state, when a pass saves its columns and the next one replays those that
//      were accepted, against the same columns run into the state directly, bitwise.

static void check_rounds(std::mt19937& rng) {
    constexpr int kCols = q4x::kMaxCols, kDInner = R::kDInner, kQkvz = q4x::kQkvz;
    constexpr size_t kBa = 2 * R::kHv, kRule = static_cast<size_t>(R::kHv) * R::kDk * R::kDk;
    constexpr size_t kHist = static_cast<size_t>(R::kPleHist) * R::kDH;
    const float eps_n = 1e-6f / R::kDk, scale = 1.0f / std::sqrt(static_cast<float>(R::kDk));
    unsigned bad = 0;
    unsigned* count = to_dev(std::vector<unsigned>{0});
    // Columns [0, kCols) are those of the first pass, the others those of the second.
    const float *in = to_dev(randn(2ull * kCols * kQkvz, rng, 2.f)), *ba_in = to_dev(randn(2 * kCols * kBa, rng, 2.f));
    const float *nv = to_dev(randn(2ull * kCols * R::kDH, rng)), *gv = to_dev(randn(2ull * kCols * R::kDH, rng));
    const float *R0 = to_dev(randn(2ull * kCols * R::kDH, rng, 2.f));
    const float *w = to_dev(randn(static_cast<size_t>(R::kConvC) * 4, rng, 0.5f)), *dt = to_dev(randn(R::kHv, rng));
    const float* a = to_dev(randn(R::kHv, rng, 0.5f, -3.f));
    std::vector<__half> half(static_cast<size_t>(R::kDH) * 4);
    for (__half& x : half) x = __float2half(randn(1, rng, 0.5f)[0]);
    const __half* pw = to_dev(half);
    const float *conv0 = to_dev(randn(3 * R::kConvC, rng, 2.f)), *rule0 = to_dev(randn(kRule, rng, 0.05f));
    const float* hist0 = to_dev(randn(kHist, rng, 1.5f));
    // One set of states and outputs for the columns run directly, one for those of rounds.
    struct Side {
        float *in, *ba, *conv, *o, *nv, *gv, *R, *conv_state, *rule, *hist;
    };
    const auto side = [&] {
        return Side{dev_n<float>(2ull * kCols * kQkvz), dev_n<float>(2 * kCols * kBa),
                    dev_n<float>(2ull * kCols * R::kConvC), dev_n<float>(2ull * kCols * kDInner),
                    dev_n<float>(2ull * kCols * R::kDH), dev_n<float>(2ull * kCols * R::kDH),
                    dev_n<float>(2ull * kCols * R::kDH), dev_n<float>(3 * R::kConvC), dev_n<float>(kRule),
                    dev_n<float>(kHist)};
    };
    const Side want = side(), got = side();
    float* saved = dev_n<float>(static_cast<size_t>(kCols) * q4x::kGdnSaved);
    float* ple_saved = dev_n<float>(static_cast<size_t>(kCols) * R::kDH);
    const auto copy = [&](float* to, const float* from, size_t n) {
        if (n) CK(cudaMemcpy(to, from, n * sizeof(float), cudaMemcpyDeviceToDevice));
    };
    const auto same = [&](const float* x, const float* y, size_t n) {
        k_count_diff<<<256, 256>>>(reinterpret_cast<const uint32_t*>(x), reinterpret_cast<const uint32_t*>(y), n,
                                   count);
    };
    const auto begin = [&](const Side& s) {
        copy(s.conv_state, conv0, 3 * R::kConvC);
        copy(s.rule, rule0, kRule);
        copy(s.hist, hist0, kHist);
    };
    // Columns [first, first + n) of the inputs become columns [at, at + n) of a pass. Beta and alpha lie `due` later.
    const auto feed = [&](const Side& s, int first, int n, int at, int due) {
        copy(s.in + static_cast<size_t>(at) * kQkvz, in + static_cast<size_t>(first) * kQkvz, n * size_t{kQkvz});
        copy(s.ba + (due + at) * kBa, ba_in + first * kBa, n * kBa);
        copy(s.nv + static_cast<size_t>(at) * R::kDH, nv + static_cast<size_t>(first) * R::kDH, n * size_t{R::kDH});
        copy(s.gv + static_cast<size_t>(at) * R::kDH, gv + static_cast<size_t>(first) * R::kDH, n * size_t{R::kDH});
        copy(s.R + static_cast<size_t>(at) * R::kDH, R0 + static_cast<size_t>(first) * R::kDH, n * size_t{R::kDH});
    };
    const auto run = [&](const Side& s, int T, int due, bool save) {
        const int channels = save ? q4x::kGdnSaved : R::kConvC;
        q4x::k_gdn_conv<<<(channels + 127) / 128, 128>>>(s.in, kQkvz, s.ba, s.conv_state, w, s.conv, T, saved, due,
                                                         save);
        q4x::k_gdn<<<dim3(R::kHv, R::kDk / q4x::kGdnRows), 256>>>(s.conv, s.ba, dt, a, s.rule, s.o, T, eps_n, scale,
                                                                  due, save);
        q4x::k_ple_conv_add<<<R::kDH / 128, 128>>>(s.nv, s.gv, s.hist, pw, s.R, T, ple_saved, due, save);
        CK(cudaGetLastError());
    };
    const auto same_states = [&] {
        same(got.conv_state, want.conv_state, 3 * R::kConvC);
        same(got.rule, want.rule, kRule);
        same(got.hist, want.hist, kHist);
    };
    for (const int T : {1, 2, 3, 12, kCols}) {
        for (const int next : {1, 7, kCols}) {
            for (int n = 1; n <= T; ++n) {
                begin(got);
                feed(got, 0, T, 0, 0);
                run(got, T, 0, true);
                begin(want);
                same_states();  // nothing is accepted yet
                feed(want, 0, n, 0, 0);
                run(want, n, 0, false);
                same(got.conv, want.conv, static_cast<size_t>(n) * R::kConvC);
                same(got.o, want.o, static_cast<size_t>(n) * kDInner);
                same(got.R, want.R, static_cast<size_t>(n) * R::kDH);
                // The next pass replays n columns, and saves its own.
                feed(got, kCols, next, 0, n);
                run(got, next, n, true);
                same_states();
                feed(want, kCols, next, 0, 0);
                run(want, next, 0, false);
                same(got.conv + static_cast<size_t>(n) * R::kConvC, want.conv, static_cast<size_t>(next) * R::kConvC);
                same(got.o, want.o, static_cast<size_t>(next) * kDInner);
                same(got.R, want.R, static_cast<size_t>(next) * R::kDH);
                // And a pass without columns replays those.
                run(got, 0, next, true);
                same_states();
            }
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&bad, count, sizeof(bad), cudaMemcpyDeviceToHost));
        CK(cudaMemset(count, 0, sizeof(bad)));
        std::printf("rounds of %2d columns, 1 to %2d accepted, bitwise: %u mismatches\n", T, T, bad);
        g_bad += bad;
    }
    for (const Side& s : {want, got}) {
        for (float* p : {s.in, s.ba, s.conv, s.o, s.nv, s.gv, s.R, s.conv_state, s.rule, s.hist}) CK(cudaFree(p));
    }
    for (const float* p : {in, ba_in, nv, gv, R0, w, dt, a, conv0, rule0, hist0}) CK(cudaFree(const_cast<float*>(p)));
    for (void* p : {static_cast<void*>(saved), static_cast<void*>(ple_saved), static_cast<void*>(count),
                    static_cast<void*>(const_cast<__half*>(pw))}) {
        CK(cudaFree(p));
    }
}

// ---- The draft layer's own kernels (§3.10). The whole layer, on real weights: check_draft.cu.
template <int code>
static void check_draft_input(const std::string& type, std::mt19937& rng) {
    constexpr int T = 3, kIn = R::kHc * 2 * R::kD;
    const float eps = 1e-6f;
    const size_t row = akd::qt_bytes(code, R::kD);
    const std::vector<uint8_t> rows = random_quant(code, T, R::kD, rng);
    const std::vector<float> enorm = randn(R::kD, rng, 0.2f, 1.f), hnorm = randn(R::kDH, rng, 0.2f, 1.f);
    // h of the first column comes from elsewhere than that of the others.
    std::vector<float> h0 = randn(R::kDH, rng, 3.f), h = randn(static_cast<size_t>(T) * R::kDH, rng, 3.f);
    for (int i = 0; i < R::kD; ++i) h[i] *= 100.f;  // streams of unequal size: one norm for all of them
    uint8_t* d_rows = to_dev(rows);
    float *d_h0 = to_dev(h0), *d_h = to_dev(h), *d_en = to_dev(enorm), *d_hn = to_dev(hnorm);
    int8_t* xq = dev_n<int8_t>(static_cast<size_t>(T) * kIn);
    float* xd = dev_n<float>(static_cast<size_t>(T) * kIn / 32);
    q4x::k_mtp_in<code><<<T, 256>>>(d_rows, row, d_h0, d_h, d_en, d_hn, xq, xd, eps);
    CK(cudaGetLastError());
    const std::vector<int8_t> q = to_host(xq, static_cast<size_t>(T) * kIn);
    const std::vector<float> d = to_host(xd, static_cast<size_t>(T) * kIn / 32);
    std::vector<float> want(q.size());
    for (int c = 0; c < T; ++c) {
        std::vector<float> emb(R::kD);
        akd::ref::dequant_row(code, rows.data() + c * row, emb.data(), R::kD);
        R::mtp_in(emb.data(), c == 0 ? h0.data() : &h[static_cast<size_t>(c - 1) * R::kDH], enorm.data(), hnorm.data(),
                  &want[static_cast<size_t>(c) * kIn], eps);
    }
    // The two norms differ in their last bits, so a value may round the other way: it is at most half a step off.
    std::vector<float> step(d.size()), off(q.size()), zero(q.size());
    for (size_t i = 0; i < q.size(); ++i) step[i / 32] = std::fmax(step[i / 32], std::fabs(want[i]) / 127.f);
    for (size_t i = 0; i < q.size(); ++i) {
        const float s = step[i / 32];
        off[i] = static_cast<float>(q[i]) - (s > 0.f ? want[i] / s : 0.f);
    }
    for (float& s : step) s = __half2float(__float2half(s));
    expect_close("draft input " + type + ", scales", d.data(), step.data(), d.size(), 1e-3, 6e-5);
    expect_close("draft input " + type + ", steps off", off.data(), zero.data(), off.size(), 0.501, 1.0);
    for (float* p : {d_h0, d_h, d_en, d_hn, xd}) CK(cudaFree(p));
    CK(cudaFree(d_rows));
    CK(cudaFree(xq));
}

// k_attn_keys writes the cache that k_attn_prep writes.
static void check_draft_keys(std::mt19937& rng) {
    constexpr int T = 5, kPos = 3;
    constexpr size_t kKv = R::kHkv * R::kHd;
    const float theta_scale = std::pow(1e7f, -2.0f / 64.0f);
    float* qg = to_dev(randn(static_cast<size_t>(T) * R::kHq * 2 * R::kHd, rng, 2.f));
    float *k = to_dev(randn(T * kKv, rng, 2.f)), *v = to_dev(randn(T * kKv, rng, 1.f));
    float *qw = to_dev(randn(R::kHd, rng, 0.2f, 1.f)), *kw = to_dev(randn(R::kHd, rng, 0.2f, 1.f));
    float* q = dev_n<float>(static_cast<size_t>(T) * R::kHq * R::kHd);
    __half* cache[4];
    for (auto& c : cache) c = dev_n<__half>((T + kPos + 1) * kKv);
    q4x::k_attn_prep<<<dim3((R::kHq + R::kHkv + 7) / 8, T), 256>>>(qg, k, v, qw, kw, q, cache[0], cache[1], kPos, 1e-6f,
                                                                    theta_scale);
    q4x::k_attn_keys<<<T, 32 * R::kHkv>>>(k, v, kw, cache[2], cache[3], kPos, 1e-6f, theta_scale);
    CK(cudaGetLastError());
    std::vector<uint16_t> got[4];
    for (int i = 0; i < 4; ++i) got[i] = to_host(reinterpret_cast<uint16_t*>(cache[i]), (T + kPos + 1) * kKv);
    expect_bits("draft fill, keys = attention's", got[2].data(), got[0].data(), got[0].size());
    expect_bits("draft fill, values = attention's", got[3].data(), got[1].data(), got[1].size());
    for (float* p : {qg, k, v, qw, kw, q}) CK(cudaFree(p));
    for (__half* p : cache) CK(cudaFree(p));
}

// Tensor-core Q8_0 trunk products (qwen4exp_tc.cuh) against akd::ref::qgemv_q8_0_s32_dot, bitwise: every trunk and
// draft-layer Q8_0 shape, widths 1..1024, random and extreme scales/activations, plus k_hc_mix_tc.
static void check_tc_q8_0(std::mt19937& rng) {
    using namespace q4x;
    const float edges[] = {0.f, std::ldexp(1.f, -24), std::ldexp(3.f, -24), std::ldexp(1023.f, -24), 65504.f};
    const auto make_acts = [&](int K, int max_cols, bool extreme, std::vector<int8_t>& xq, std::vector<float>& xd) {
        const size_t n = static_cast<size_t>(max_cols) * K;
        xq.resize(n);
        xd.resize(n / 32);
        for (size_t i = 0; i < n; i += 32) {
            if (!extreme) {
                for (size_t j = 0; j < 32; ++j) xq[i + j] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
                xd[i / 32] = std::ldexp(1.f + static_cast<float>(rng() % 1024) / 1024.f,
                                        -8 + static_cast<int>(rng() % 6));
            } else {
                const bool zero = rng() % 16 == 0;
                const int kind = static_cast<int>(rng() % 4);
                for (size_t j = 0; j < 32; ++j) {
                    int8_t v = kind == 0 ? int8_t{127} : kind == 1 ? int8_t{-128} : ((j & 1) ? int8_t{127} : int8_t{-128});
                    xq[i + j] = zero ? int8_t{0} : v;
                }
                xd[i / 32] = zero ? 0.f : edges[rng() % 5];
            }
        }
    };
    const auto make_weights = [&](int rows, int K, bool extreme) {
        std::vector<uint8_t> w = random_quant(akd::kQtQ8_0, rows, K, rng);
        if (!extreme) return w;
        const size_t nb = static_cast<size_t>(rows) * (K / 32);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + b * 34;
            const __half h = __float2half(edges[rng() % 5]);
            std::memcpy(blk, &h, 2);
            const int kind = static_cast<int>(rng() % 3);
            for (int j = 0; j < 32; ++j) {
                blk[2 + j] = static_cast<uint8_t>(kind == 0 ? int8_t{127} : kind == 1 ? int8_t{-128}
                                                                                      : ((j & 1) ? int8_t{-128} : int8_t{127}));
            }
        }
        return w;
    };

    struct Shape {
        int rows, K;
    };
    const Shape shapes[] = {
        {64, 2048},   {256, 8192},  {260, 8192},  {512, 2048}, {2048, 512},
        {2048, 4096}, {8192, 256},  {8192, 2048}, {12288, 2048},
    };
    const int widths[] = {1024, 1000, 17, 16, 12, 8, 7, 6, 4, 3, 2, 1};

    // First verify narrow k_gemv_s32 and both wide tensor-core kernels directly against the CPU scalar reference on all
    // 5 K values (with non-multiple-of-32/128 rows = 37 and 260), both random and extreme.
    for (const bool extreme : {false, true}) {
        for (const int K : {256, 512, 2048, 4096, 8192}) {
            const int rows = K == 8192 ? 260 : 37;
            const int ncols = 17;
            Pool m;
            const std::vector<uint8_t> hw = make_weights(rows, K, extreme);
            std::vector<int8_t> hxq;
            std::vector<float> hxd;
            make_acts(K, ncols, extreme, hxq, hxd);
            const size_t rb = static_cast<size_t>(K / 32) * 34;
            std::vector<float> want(static_cast<size_t>(ncols) * rows);
            for (int c = 0; c < ncols; ++c) {
                for (int r = 0; r < rows; ++r) {
                    want[static_cast<size_t>(c) * rows + r] = akd::ref::qgemv_q8_0_s32_dot(
                        hw.data() + static_cast<size_t>(r) * rb, hxq.data() + static_cast<size_t>(c) * K,
                        hxd.data() + static_cast<size_t>(c) * (K / 32), K);
                }
            }
            const uint8_t* dw = m.to(hw);
            const int8_t* dxq = m.to(hxq);
            const float* dxd = m.to(hxd);
            float* dy = m.n<float>(want.size());
            const std::string tag =
                std::string(extreme ? "tc Q8_0 extreme " : "tc Q8_0 ") + std::to_string(rows) + "x" + std::to_string(K);
            for (const int w : {1, 2, 3, 4, 6, 7, 8, 12, 16, 17}) {
                CK(cudaMemset(dy, 0xff, want.size() * sizeof(float)));
                if (!launch_q8_0_s32(dw, dxq, dxd, dy, rows, rows, K, w, nullptr)) ++g_bad;
                CK(cudaGetLastError());
                expect_bits(tag + " dispatch T=" + std::to_string(w),
                            reinterpret_cast<const uint32_t*>(to_host(dy, static_cast<size_t>(w) * rows).data()),
                            reinterpret_cast<const uint32_t*>(want.data()), static_cast<size_t>(w) * rows);
            }
            // Verify k_gemv_s32<1> (gemv_nc < 4 fallback) directly on random and extreme inputs too.
            CK(cudaMemset(dy, 0xff, want.size() * sizeof(float)));
            k_gemv_s32<1><<<dim3((rows + 3) / 4, ncols), 128>>>(dw, dxq, dxd, dy, rows, rows, K, ncols);
            CK(cudaGetLastError());
            expect_bits(tag + " k_gemv_s32<1> T=17",
                        reinterpret_cast<const uint32_t*>(to_host(dy, want.size()).data()),
                        reinterpret_cast<const uint32_t*>(want.data()), want.size());
            // Force both wide tensor-core kernels (1M and 2M) at T=17 to verify tail clamping against scalar ref.
            CK(cudaMemset(dy, 0xff, want.size() * sizeof(float)));
            switch (K) {
                case 256: tc_launch_cfg<256, 8, 4, 1, 4>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 512: tc_launch_cfg<512, 8, 4, 1, 4>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 2048: tc_launch_cfg<2048, 8, 4, 1, 4>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 4096: tc_launch_cfg<4096, 8, 4, 1, 4>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 8192: tc_launch_cfg<8192, 8, 4, 1, 4>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
            }
            CK(cudaGetLastError());
            expect_bits(tag + " wide-1m T=17",
                        reinterpret_cast<const uint32_t*>(to_host(dy, want.size()).data()),
                        reinterpret_cast<const uint32_t*>(want.data()), want.size());
            CK(cudaMemset(dy, 0xff, want.size() * sizeof(float)));
            switch (K) {
                case 256: tc2m_launch_cfg<256, 8, 4, 1, 2>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 512: tc2m_launch_cfg<512, 8, 4, 1, 2>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 2048: tc2m_launch_cfg<2048, 8, 4, 1, 2>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 4096: tc2m_launch_cfg<4096, 8, 4, 1, 2>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
                case 8192: tc2m_launch_cfg<8192, 8, 4, 1, 2>(dw, dxq, dxd, dy, rows, rows, ncols, nullptr); break;
            }
            CK(cudaGetLastError());
            expect_bits(tag + " wide-2m T=17",
                        reinterpret_cast<const uint32_t*>(to_host(dy, want.size()).data()),
                        reinterpret_cast<const uint32_t*>(want.data()), want.size());
        }
    }

    // Full trunk & draft-layer shapes across all widths 1..1024: k_gemv_s32<1> (already proved bit-equal to scalar ref)
    // vs launch_q8_0_s32 on every element, with sentinel column past ncols untouched.
    unsigned int* diff_count = dev_n<unsigned int>(1);
    for (const Shape& sh : shapes) {
        Pool m;
        const std::vector<uint8_t> hw = make_weights(sh.rows, sh.K, false);
        std::vector<int8_t> hxq;
        std::vector<float> hxd;
        make_acts(sh.K, 1024, false, hxq, hxd);
        const uint8_t* dw = m.to(hw);
        const int8_t* dxq = m.to(hxq);
        const float* dxd = m.to(hxd);
        const size_t ny = static_cast<size_t>(1025) * sh.rows;
        float *want = m.n<float>(ny), *got = m.n<float>(ny);
        k_gemv_s32<1><<<dim3((sh.rows + 3) / 4, 1024), 128>>>(dw, dxq, dxd, want, sh.rows, sh.rows, sh.K, 1024);
        CK(cudaGetLastError());
        uint64_t bad = 0;
        size_t total = 0;
        for (const int T : widths) {
            const size_t n = static_cast<size_t>(T) * sh.rows;
            CK(cudaMemset(got, 0x5a, (n + sh.rows) * sizeof(float)));
            CK(cudaMemset(want + n, 0x5a, sh.rows * sizeof(float)));
            if (!launch_q8_0_s32(dw, dxq, dxd, got, sh.rows, sh.rows, sh.K, T, nullptr)) ++g_bad;
            CK(cudaMemset(diff_count, 0, sizeof(unsigned int)));
            const size_t check_n = n + sh.rows;
            k_count_diff<<<static_cast<unsigned>((check_n + 255) / 256), 256>>>(
                reinterpret_cast<const uint32_t*>(got), reinterpret_cast<const uint32_t*>(want), check_n, diff_count);
            CK(cudaGetLastError());
            bad += to_host(diff_count, 1)[0];
            total += check_n;
        }
        const std::string label = "tc Q8_0 shape " + std::to_string(sh.rows) + "x" + std::to_string(sh.K);
        std::printf("%-52s %zu values, bitwise: %llu mismatches%s\n", label.c_str(), total,
                    static_cast<unsigned long long>(bad), bad ? "  FAILED" : "");
        if (bad) ++g_bad;
    }
    CK(cudaFree(diff_count));

    // k_hc_mix_tc against k_gemv_s32<1> + k_hc_pre<true>, bitwise across widths 1..1024 (sentinel column untouched).
    const float eps = 1e-6f;
    for (const int T : {1, 2, 7, 16, 17, 1000, 1024}) {
        Pool m;
        const size_t cols = T + 1, n = cols * kDH;
        std::vector<float> residual = randn(n, rng, 2.f);
        const float* o = m.to(randn(static_cast<size_t>(T) * kD, rng));
        const float* inj = m.to(randn(static_cast<size_t>(T) * kHc, rng, 2.f));
        const float* gamma = m.to(randn(kDH, rng, 0.2f, 1.f));
        const uint8_t* up = m.to(random_quant(akd::kQtQ8_0, kDH, kLow, rng));
        int8_t* loq = m.n<int8_t>(static_cast<size_t>(T) * kLow);
        float* lod = m.n<float>(static_cast<size_t>(T) * kLow / 32);
        const float* lo = m.to(randn(static_cast<size_t>(T) * kLow, rng));
        k_quant<<<T, 256>>>(lo, loq, lod, static_cast<size_t>(T) * kLow);
        float *Ra = m.to(residual), *Rb = m.to(residual), *xn = m.n<float>(n), *inv = m.n<float>(cols * kHc),
              *g = m.n<float>(n), *ca = m.n<float>(cols * kD), *cb = m.n<float>(cols * kD),
              *da = m.n<float>(cols * kD / 32), *db = m.n<float>(cols * kD / 32);
        int8_t *qa = m.n<int8_t>(cols * kD), *qb = m.n<int8_t>(cols * kD);
        int8_t* xq_tmp = m.n<int8_t>(n);
        float* xd_tmp = m.n<float>(n / 32);
        k_hc_post<<<dim3(kDH / 256, T), 256>>>(Ra, o, inj);
        k_hc_norm<<<dim3(kHc, T), 256>>>(Ra, gamma, xn, xq_tmp, xd_tmp, eps);
        k_hc_add_norm<true><<<dim3(kHc, T), 256>>>(Rb, o, inj, gamma, inv, xq_tmp, xd_tmp, eps);
        k_gemv_s32<1><<<dim3(kDH / 4, T), 128>>>(up, loq, lod, g, kDH, kDH, kLow, T);
        k_hc_pre<true><<<dim3(kD / 256, T), 256>>>(xn, g, ca, qa, da);
        k_hc_mix_tc<<<hc_mix_tc_grid(T), kHcMixTcThreads>>>(Rb, inv, gamma, up, loq, lod, cb, qb, db, T);
        CK(cudaGetLastError());
        const std::string at = " T " + std::to_string(T);
        expect_same("hc_mix_tc" + at, cb, ca, cols * kD);
        expect_same("hc_mix_tc q8_1 values" + at, qb, qa, cols * kD);
        expect_same("hc_mix_tc q8_1 scales" + at, db, da, cols * kD / 32);
    }
}

static double chi_sq_crit_001(int df) {
    // Upper 0.001 critical value (Wilson-Hilferty approximation, exact to <1% for df >= 1,
    // with exact table for small df).
    static const double kSmall[] = {0.0, 10.828, 13.816, 16.266, 18.467, 20.515, 22.458, 24.322,
                                    26.124, 27.877, 29.588, 31.264, 32.909, 34.528, 36.123, 37.697};
    if (df >= 1 && df <= 15) return kSmall[df];
    const double d = static_cast<double>(df);
    const double z = 3.0902323;
    const double t = 1.0 - 2.0 / (9.0 * d) + z * std::sqrt(2.0 / (9.0 * d));
    return d * t * t * t;
}

static void check_sampling(std::mt19937& rng) {
    // 1. Exact GPU vs CPU parity across 64 and 248,320 vocab, including ties, -0.0f, and edge values.
    {
        const int V = 248320;
        const int C = 4;
        std::vector<float> logits(static_cast<size_t>(C) * V);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        for (float& v : logits) v = nd(rng);
        // Inject exact ties and -0.0f / +0.0f at the top of column 1.
        for (int t = 100; t < 112; ++t) logits[V + t] = 9.5f;
        logits[2 * V + 5] = -0.0f;
        logits[2 * V + 6] = +0.0f;
        // All-equal logits in column 3 (stress tie-breaking across all 248,320 tokens).
        std::fill(logits.begin() + 3 * V, logits.end(), 1.25f);

        float* d_logits = to_dev(logits);
        int32_t* d_out = dev_n<int32_t>(C);
        const hyperburn_sampling cases[] = {
            {0.8f, 1.0f, 0, 12345ull},
            {0.8f, 1.0f, 40, 23456ull},
            {0.8f, 0.9f, 0, 34567ull},
            {0.9f, 0.85f, 32, 45678ull},
            {1e30f, 1.0f, 0, 56789ull},
            {1e30f, 0.5f, 16, 67890ull},
            {FLT_MAX, 1.0f, 0, 71234ull},
            {INFINITY, 1.0f, 0, 78901ull},
            {1e-6f, 0.9f, 10, 89012ull},
            {1e-40f, 0.9f, 10, 90123ull},
        };
        long mismatches = 0;
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const hyperburn_sampling& s = cases[ci];
            const int32_t pos0 = static_cast<int32_t>(1000 + ci * 17);
            CK(hyperburn::cuda::launch_sample_columns(d_logits, V, C, pos0, s, d_out, nullptr));
            const std::vector<int32_t> gpu = to_host(d_out, C);
            for (int c = 0; c < C; ++c) {
                const int32_t cpu = hyperburn::sample::sample_cpu(logits.data() + static_cast<size_t>(c) * V, V,
                                                                pos0 + c, s);
                if (gpu[c] != cpu || gpu[c] < 0 || gpu[c] >= V) {
                    if (mismatches < 4) {
                        std::printf("  sample parity case %zu col %d: gpu=%d cpu=%d\n", ci, c, gpu[c], cpu);
                    }
                    ++mismatches;
                }
            }
        }
        std::printf("%-52s %8d values, bitwise: %ld mismatches\n", "k_sample_columns vs sample_cpu (248320 vocab)",
                    static_cast<int>(sizeof(cases) / sizeof(cases[0])) * C, mismatches);
        g_bad += mismatches;
        CK(cudaFree(d_logits));
        CK(cudaFree(d_out));
    }

    // 2. The drafts' sampler against the CPU's: with ties, with equal logits only, and with settings that allow more
    // tokens than it takes. The probability it gives a draft, and that of the most likely one, against sums in double.
    {
        const int V = 65536;
        const int C = 4;
        const int kPositions = 8;
        std::vector<float> logits(static_cast<size_t>(C) * V);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        for (float& v : logits) v = nd(rng);
        for (int t = 100; t < 112; ++t) logits[V + 37 * t] = 9.5f;
        for (int t = 0; t < V; ++t) logits[2 * V + t] = t % 3 == 0 ? -0.0f : t % 3 == 1 ? 0.0f : -1.0f;
        std::fill(logits.begin() + 3 * V, logits.end(), 1.25f);
        float* d_logits = to_dev(logits);
        q4x::Draft* d_out = dev_n<q4x::Draft>(1);
        const auto probability = [&](const float* row, int32_t token, const hyperburn_sampling& s) {
            std::vector<int32_t> order(V);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                return hyperburn::sample::rank_key(row[a], a) > hyperburn::sample::rank_key(row[b], b);
            });
            const auto mass = [&](int32_t t) {
                return std::exp(static_cast<double>(
                    hyperburn::sample::scaled_logit(row[t], row[order[0]], s.temperature)));
            };
            double all = 0.0, kept = 0.0;
            for (int i = 0; i < s.top_k; ++i) all += mass(order[i]);
            for (int i = 0; i < s.top_k && kept < static_cast<double>(s.top_p) * all; ++i) kept += mass(order[i]);
            return mass(token) / kept;
        };
        const auto differ = [](float got, double want) { return !(std::abs(got - want) <= 1e-4 * want); };
        const hyperburn_sampling cases[] = {
            {1.0f, 0.95f, 20, 12345ull},     {0.8f, 1.0f, 40, 23456ull}, {0.8f, 0.9f, 0, 34567ull},
            {1.5f, 1.0f, 0, 45678ull},       {1.0f, 0.95f, 2, 56789ull}, {1.0f, 0.95f, q4x::kDraftTopK, 67890ull},
            {1.0f, 0.5f, 1000, 78901ull},    {INFINITY, 1.0f, 30, 89012ull},
            {1e30f, 0.5f, 16, 90123ull},     {1e-40f, 0.9f, 10, 91234ull},
        };
        long mismatches = 0, wrong_p = 0;
        int n = 0;
        for (const hyperburn_sampling& s : cases) {
            hyperburn_sampling taken = s;
            if (s.top_k == 0 || s.top_k > q4x::kDraftTopK) taken.top_k = q4x::kDraftTopK;
            for (int c = 0; c < C; ++c) {
                const size_t row = static_cast<size_t>(c) * V;
                for (int i = 0; i < kPositions; ++i, ++n) {
                    const int32_t pos = 1000 + 17 * n;
                    CK(q4x::launch_draft_sample(d_logits + row, V, pos, s, d_out, nullptr));
                    const auto [gpu, p] = to_host(d_out, 1)[0];
                    const int32_t cpu = hyperburn::sample::sample_cpu(logits.data() + row, V, pos, taken);
                    if (gpu != cpu && ++mismatches < 4) {
                        std::printf("  draft sample top_k %d top_p %g col %d pos %d: gpu=%d cpu=%d\n", s.top_k, s.top_p,
                                    c, pos, gpu, cpu);
                    }
                    const double want = probability(logits.data() + row, gpu, taken);
                    if (differ(p, want) && ++wrong_p < 4) {
                        std::printf("  draft sample top_k %d top_p %g col %d pos %d: p gpu=%g cpu=%g\n", s.top_k,
                                    s.top_p, c, pos, p, want);
                    }
                }
            }
        }
        std::printf("%-52s %8d values, bitwise: %ld mismatches\n", "k_draft_sample vs sample_cpu (65536 vocab)", n,
                    mismatches);
        for (int c = 0; c < C; ++c, ++n) {
            const float* row = logits.data() + static_cast<size_t>(c) * V;
            const int32_t best = static_cast<int32_t>(std::max_element(row, row + V) - row);
            const q4x::Draft draft{best, -1.f};
            CK(cudaMemcpy(d_out, &draft, sizeof draft, cudaMemcpyHostToDevice));
            q4x::k_draft_p<<<1, hyperburn::cuda::kSampleThreads>>>(d_logits + static_cast<size_t>(c) * V, V, d_out);
            const auto [token, p] = to_host(d_out, 1)[0];
            const double want = probability(row, best, {1.f, 1.f, V, 0});
            if (token != best || differ(p, want)) {
                ++wrong_p;
                std::printf("  most likely draft col %d: p gpu=%g cpu=%g\n", c, p, want);
            }
        }
        std::printf("%-52s %8d values, within 1e-4: %ld mismatches\n", "a draft's probability vs the CPU", n, wrong_p);
        g_bad += mismatches + wrong_p;
        CK(cudaFree(d_logits));
        CK(cudaFree(d_out));
    }

    // 3. 20,000-draw chi-squared goodness-of-fit tests on the GPU for top-k, top-p, and both.
    {
        constexpr int V = 32;
        constexpr int N = 20000;
        std::vector<float> fixed(V);
        for (int t = 0; t < V; ++t) fixed[t] = 3.0f - 0.35f * static_cast<float>((t * 7 + 3) % V);
        // Replicate into 100 columns to draw 20,000 samples in 200 launches (varying pos0).
        constexpr int B = 100;
        std::vector<float> batch(static_cast<size_t>(B) * V);
        for (int c = 0; c < B; ++c) std::copy(fixed.begin(), fixed.end(), batch.begin() + static_cast<size_t>(c) * V);
        float* d_logits = to_dev(batch);
        int32_t* d_out = dev_n<int32_t>(B);

        const struct {
            const char* name;
            hyperburn_sampling s;
        } tests[] = {
            {"sample chi2 top-k (20000 draws)", {0.8f, 1.0f, 8, 0x1111ull}},
            {"sample chi2 top-p (20000 draws)", {0.8f, 0.75f, 0, 0x2222ull}},
            {"sample chi2 top-k + top-p (20000 draws)", {0.9f, 0.80f, 12, 0x3333ull}},
        };

        for (const auto& tc : tests) {
            // Compute exact analytical probabilities for fixed logits under tc.s.
            std::vector<int> order(V);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return hyperburn::sample::rank_key(fixed[a], a) > hyperburn::sample::rank_key(fixed[b], b);
            });
            const float max_l = fixed[order[0]];
            int keep = (tc.s.top_k > 0 && tc.s.top_k < V) ? tc.s.top_k : V;
            std::vector<double> w(V, 0.0);
            double sum = 0.0;
            for (int i = 0; i < keep; ++i) {
                w[order[i]] = std::exp(static_cast<double>((fixed[order[i]] - max_l) / tc.s.temperature));
                sum += w[order[i]];
            }
            if (tc.s.top_p < 1.0f) {
                double cum = 0.0;
                int m = 0;
                for (int i = 0; i < keep; ++i) {
                    cum += w[order[i]];
                    m = i + 1;
                    if (cum >= static_cast<double>(tc.s.top_p) * sum) break;
                }
                for (int i = m; i < keep; ++i) w[order[i]] = 0.0;
                keep = std::max(1, m);
            }
            double kept_sum = 0.0;
            for (int i = 0; i < keep; ++i) kept_sum += w[order[i]];
            std::vector<double> prob(V, 0.0);
            for (int i = 0; i < keep; ++i) prob[order[i]] = w[order[i]] / kept_sum;

            std::vector<int> counts(V, 0);
            for (int step = 0; step < N / B; ++step) {
                CK(hyperburn::cuda::launch_sample_columns(d_logits, V, B, step * B, tc.s, d_out, nullptr));
                const std::vector<int32_t> h = to_host(d_out, B);
                for (int32_t tok : h) {
                    if (tok < 0 || tok >= V) {
                        ++g_bad;
                    } else {
                        ++counts[tok];
                    }
                }
            }
            long outside = 0;
            double chi2 = 0.0;
            int support = 0;
            for (int t = 0; t < V; ++t) {
                if (prob[t] == 0.0) {
                    outside += counts[t];
                } else {
                    const double exp_c = prob[t] * N;
                    const double diff = counts[t] - exp_c;
                    chi2 += diff * diff / exp_c;
                    ++support;
                }
            }
            const int df = std::max(1, support - 1);
            const double crit = chi_sq_crit_001(df);
            const bool ok = outside == 0 && chi2 <= crit;
            std::printf("%-52s df=%2d chi2=%6.2f (crit %.2f) out=%ld: %s\n", tc.name, df, chi2, crit, outside,
                        ok ? "0 failures" : "1 failures");
            if (!ok) ++g_bad;
        }
        CK(cudaFree(d_logits));
        CK(cudaFree(d_out));
    }
}

static void check_kv_modes(std::mt19937& rng) {
    using namespace q4x;
    // 1. Round-trip error per format (fp16, kv8, k8v4), k_attn_keys_kv == k_attn_prep_kv, and bit-equality between
    //    k_attn_kv and k_attn_columns_kv (both dense and sparse).
    constexpr int T = 40;
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1e7f, -2.0f / static_cast<float>(kNRot));
    const std::vector<float> qg = randn(T * kHq * 2 * kHd, rng);
    const std::vector<float> kin = randn(T * kHkv * kHd, rng);
    const std::vector<float> vin = randn(T * kHkv * kHd, rng);
    const std::vector<float> qw = randn(kHd, rng, 0.3f, 1.0f);
    const std::vector<float> kw = randn(kHd, rng, 0.3f, 1.0f);

    float *dqg = to_dev(qg), *dkin = to_dev(kin), *dvin = to_dev(vin), *dqw = to_dev(qw), *dkw = to_dev(kw);
    float *dqf = dev_n<float>(T * kHq * kHd), *dy_fp16 = dev_n<float>(T * kHq * kHd);
    float *dy_a = dev_n<float>(T * kHq * kHd), *dy_b = dev_n<float>(T * kHq * kHd);
    __half *dkc = dev_n<__half>(T * kHkv * kHd), *dvc = dev_n<__half>(T * kHkv * kHd);
    int8_t *dkq = dev_n<int8_t>(T * kHkv * kHd), *dvq = dev_n<int8_t>(T * kHkv * kHd);
    __half *dks = dev_n<__half>(T * kHkv), *dvs = dev_n<__half>(T * kHkv);
    uint32_t* dvq4 = dev_n<uint32_t>(T * kHkv * kV4WordsPerHead);
    __half2* dvs4 = dev_n<__half2>(T * kHkv * kV4GroupsPerHead);
    // Second set of cache buffers to verify k_attn_keys_kv == k_attn_prep_kv bitwise.
    __half *dkc2 = dev_n<__half>(T * kHkv * kHd), *dvc2 = dev_n<__half>(T * kHkv * kHd);
    int8_t *dkq2 = dev_n<int8_t>(T * kHkv * kHd), *dvq2 = dev_n<int8_t>(T * kHkv * kHd);
    __half *dks2 = dev_n<__half>(T * kHkv), *dvs2 = dev_n<__half>(T * kHkv);
    uint32_t* dvq4_2 = dev_n<uint32_t>(T * kHkv * kV4WordsPerHead);
    __half2* dvs4_2 = dev_n<__half2>(T * kHkv * kV4GroupsPerHead);

    // Reference legacy fp16.
    k_attn_prep<<<dim3((kHq + kHkv + 7) / 8, T), 256>>>(dqg, dkin, dvin, dqw, dkw, dqf, dkc, dvc, 0, eps, theta_scale);
    k_attn<<<dim3(kHq / kAttnNr, T), 256>>>(dqf, dkc, dvc, dqg, dy_fp16, 0);
    CK(cudaGetLastError());
    const std::vector<float> ref = to_host(dy_fp16, T * kHq * kHd);

    auto run_mode = [&](auto mode_tag, const char* name, double max_rmse) {
        constexpr int M = decltype(mode_tag)::value;
        KvMut kvm{dkc, dvc, dkq, dks, dvq, dvs, dvq4, dvs4};
        KvView kvv{dkc, dvc, dkq, dks, dvq, dvs, dvq4, dvs4};
        KvMut kvm2{dkc2, dvc2, dkq2, dks2, dvq2, dvs2, dvq4_2, dvs4_2};
        KvView kvv2{dkc2, dvc2, dkq2, dks2, dvq2, dvs2, dvq4_2, dvs4_2};
        k_attn_prep_kv<M><<<dim3((kHq + kHkv + 7) / 8, T), 256>>>(dqg, dkin, dvin, dqw, dkw, dqf, kvm, 0, eps,
                                                                  theta_scale);
        k_attn_keys_kv<M><<<T, kHkv * 32>>>(dkin, dvin, dkw, kvm2, 0, eps, theta_scale);
        k_attn_kv<M><<<dim3(kHq / kAttnNr, T), 256>>>(dqf, kvv, dqg, dy_a, 0);
        k_attn_columns_kv<false, M><<<dim3(kHkv, T), 256>>>(dqf, kvv, dqg, nullptr, dy_b, 0);
        CK(cudaGetLastError());
        const std::vector<float> ya = to_host(dy_a, T * kHq * kHd);
        const std::vector<float> yb = to_host(dy_b, T * kHq * kHd);
        expect_bits(std::string("kv ") + name + " k_attn == k_attn_columns", ya.data(), yb.data(), ya.size());
        k_attn_kv<M><<<dim3(kHq / kAttnNr, T), 256>>>(dqf, kvv2, dqg, dy_b, 0);
        CK(cudaGetLastError());
        const std::vector<float> yk = to_host(dy_b, T * kHq * kHd);
        expect_bits(std::string("kv ") + name + " k_attn_keys == k_attn_prep", yk.data(), ya.data(), ya.size());
        if constexpr (M == kKvFp16) {
            expect_bits("kv fp16 == legacy k_attn", ya.data(), ref.data(), ya.size());
        } else {
            double se = 0.0, sref = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = static_cast<double>(ya[i]) - static_cast<double>(ref[i]);
                se += d * d;
                sref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double rel_rmse = std::sqrt(se / std::max(sref, 1e-12));
            const bool ok = rel_rmse <= max_rmse;
            std::printf("%-52s rel RMSE %.4f (tol %.3f): %s\n", (std::string("kv ") + name + " round-trip").c_str(),
                        rel_rmse, max_rmse, ok ? "0 failures" : "1 failures");
            if (!ok) ++g_bad;
        }
    };
    run_mode(std::integral_constant<int, kKvFp16>{}, "fp16", 0.0);
    run_mode(std::integral_constant<int, kKv8>{}, "kv8", 0.015);
    run_mode(std::integral_constant<int, kKvK8V4>{}, "k8v4", 0.10);

    // 1b. Sparse attention (k_attn_columns_kv<true, M> == compacted k_attn_kv<M>) for all 3 modes across all mod-4 tails.
    {
        constexpr int kSpPos = 2051, kSpT = 4, kSpN = kSpPos + kSpT;
        constexpr int kCompN = kIdxTopK + kIdxPool;
        Pool sp;
        const float* sqg = sp.to(randn(static_cast<size_t>(kSpT) * kHq * 2 * kHd, rng));
        const float* sq = sp.to(randn(static_cast<size_t>(kSpT) * kHq * kHd, rng));
        const float* sk = sp.to(randn(static_cast<size_t>(kSpN) * kHkv * kHd, rng));
        const float* sv = sp.to(randn(static_cast<size_t>(kSpN) * kHkv * kHd, rng));
        const float* skw = sp.to(kw);
        std::vector<int> sel(static_cast<size_t>(kSpT) * kIdxTopBlocks);
        for (int c = 0; c < kSpT; ++c) {
            std::vector<int> all((kSpPos + c + 1) / kIdxPool);
            for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int>(i);
            std::shuffle(all.begin(), all.end(), rng);
            std::sort(all.begin(), all.begin() + kIdxTopBlocks);
            std::copy(all.begin(), all.begin() + kIdxTopBlocks, sel.begin() + static_cast<size_t>(c) * kIdxTopBlocks);
        }
        const int* dsel = sp.to(sel);
        __half *skc = sp.n<__half>(kSpN * kHkv * kHd), *svc = sp.n<__half>(kSpN * kHkv * kHd);
        int8_t *skq = sp.n<int8_t>(kSpN * kHkv * kHd), *svq = sp.n<int8_t>(kSpN * kHkv * kHd);
        __half *sks = sp.n<__half>(kSpN * kHkv), *svs = sp.n<__half>(kSpN * kHkv);
        uint32_t* svq4 = sp.n<uint32_t>(kSpN * kHkv * kV4WordsPerHead);
        __half2* svs4 = sp.n<__half2>(kSpN * kHkv * kV4GroupsPerHead);
        __half *ckc = sp.n<__half>(kCompN * kHkv * kHd), *cvc = sp.n<__half>(kCompN * kHkv * kHd);
        int8_t *ckq = sp.n<int8_t>(kCompN * kHkv * kHd), *cvq = sp.n<int8_t>(kCompN * kHkv * kHd);
        __half *cks = sp.n<__half>(kCompN * kHkv), *cvs = sp.n<__half>(kCompN * kHkv);
        uint32_t* cvq4 = sp.n<uint32_t>(kCompN * kHkv * kV4WordsPerHead);
        __half2* cvs4 = sp.n<__half2>(kCompN * kHkv * kV4GroupsPerHead);
        float *sy_got = sp.n<float>(kSpT * kHq * kHd), *sy_want = sp.n<float>(kSpT * kHq * kHd);

        auto compact_copy = [&](const auto& src, auto* dst, size_t per_tok, int c) {
            using Elem = typename std::decay_t<decltype(src)>::value_type;
            const int seen = kSpPos + c + 1, tail = seen % kIdxPool;
            std::vector<Elem> out(static_cast<size_t>(kIdxTopK + tail) * per_tok);
            for (int i = 0; i < kIdxTopBlocks; ++i) {
                const size_t b = sel[static_cast<size_t>(c) * kIdxTopBlocks + i];
                std::copy_n(src.begin() + b * kIdxPool * per_tok, kIdxPool * per_tok,
                            out.begin() + static_cast<size_t>(i) * kIdxPool * per_tok);
            }
            std::copy_n(src.begin() + static_cast<size_t>(seen - tail) * per_tok, static_cast<size_t>(tail) * per_tok,
                        out.begin() + static_cast<size_t>(kIdxTopK) * per_tok);
            CK(cudaMemcpy(dst, out.data(), out.size() * sizeof(Elem), cudaMemcpyHostToDevice));
        };

        auto run_sparse = [&](auto mode_tag, const char* name) {
            constexpr int M = decltype(mode_tag)::value;
            KvMut skvm{skc, svc, skq, sks, svq, svs, svq4, svs4};
            KvView skvv{skc, svc, skq, sks, svq, svs, svq4, svs4};
            KvView ckvv{ckc, cvc, ckq, cks, cvq, cvs, cvq4, cvs4};
            k_attn_keys_kv<M><<<kSpN, kHkv * 32>>>(sk, sv, skw, skvm, 0, eps, theta_scale);
            k_attn_columns_kv<true, M><<<dim3(kHkv, kSpT), 256>>>(sq, skvv, sqg, dsel, sy_got, kSpPos);
            CK(cudaGetLastError());
            const auto hkc = to_host(skc, kSpN * kHkv * kHd);
            const auto hvc = to_host(svc, kSpN * kHkv * kHd);
            const auto hkq = to_host(skq, kSpN * kHkv * kHd);
            const auto hks = to_host(sks, kSpN * kHkv);
            const auto hvq = to_host(svq, kSpN * kHkv * kHd);
            const auto hvs = to_host(svs, kSpN * kHkv);
            const auto hvq4 = to_host(svq4, kSpN * kHkv * kV4WordsPerHead);
            const auto hvs4 = to_host(svs4, kSpN * kHkv * kV4GroupsPerHead);
            for (int c = 0; c < kSpT; ++c) {
                const int tail = (kSpPos + c + 1) % kIdxPool;
                if constexpr (M == kKvFp16) {
                    compact_copy(hkc, ckc, kHkv * kHd, c);
                    compact_copy(hvc, cvc, kHkv * kHd, c);
                } else {
                    compact_copy(hkq, ckq, kHkv * kHd, c);
                    compact_copy(hks, cks, kHkv, c);
                    if constexpr (M == kKv8) {
                        compact_copy(hvq, cvq, kHkv * kHd, c);
                        compact_copy(hvs, cvs, kHkv, c);
                    } else {
                        compact_copy(hvq4, cvq4, kHkv * kV4WordsPerHead, c);
                        compact_copy(hvs4, cvs4, kHkv * kV4GroupsPerHead, c);
                    }
                }
                const size_t at = static_cast<size_t>(c) * kHq * kHd;
                k_attn_kv<M><<<dim3(kHq / kAttnNr, 1), 256>>>(sq + at, ckvv, sqg + 2 * at, sy_want + at,
                                                              kIdxTopK + tail - 1);
                CK(cudaDeviceSynchronize());
            }
            const auto got = to_host(sy_got, kSpT * kHq * kHd);
            const auto want = to_host(sy_want, kSpT * kHq * kHd);
            expect_bits(std::string("kv ") + name + " sparse k_attn_columns == k_attn", got.data(), want.data(),
                        got.size());
        };
        run_sparse(std::integral_constant<int, kKvFp16>{}, "fp16");
        run_sparse(std::integral_constant<int, kKv8>{}, "kv8");
        run_sparse(std::integral_constant<int, kKvK8V4>{}, "k8v4");
    }

    // 1c. Quantization edge cases (zeros, constant non-zero V, subnormal-scale tiny values, large finite V=1e7f).
    {
        constexpr int kET = 8;
        std::vector<float> eqg = randn(kET * kHq * 2 * kHd, rng);
        std::vector<float> ekin = randn(kET * kHkv * kHd, rng);
        std::vector<float> evin = randn(kET * kHkv * kHd, rng);
        const size_t step = kHkv * kHd;
        std::fill_n(ekin.begin() + 0 * step, step, 0.0f);
        std::fill_n(evin.begin() + 0 * step, step, 0.0f);
        std::fill_n(evin.begin() + 1 * step, step, 3.75f);
        for (size_t i = 0; i < step; ++i) {
            ekin[2 * step + i] *= 1e-9f;
            evin[2 * step + i] *= 1e-9f;
            evin[3 * step + i] = (i % 2 == 0) ? 1.0e7f : -1.0e7f;
        }
        Pool ep;
        float *deqg = ep.to(eqg), *dekin = ep.to(ekin), *devin = ep.to(evin);
        float *deqf = ep.n<float>(kET * kHq * kHd), *deya = ep.n<float>(kET * kHq * kHd),
              *deyb = ep.n<float>(kET * kHq * kHd);
        KvMut ekvm{dkc, dvc, dkq, dks, dvq, dvs, dvq4, dvs4};
        KvView ekvv{dkc, dvc, dkq, dks, dvq, dvs, dvq4, dvs4};
        auto run_edge = [&](auto mode_tag, const char* name) {
            constexpr int M = decltype(mode_tag)::value;
            k_attn_prep_kv<M><<<dim3((kHq + kHkv + 7) / 8, kET), 256>>>(deqg, dekin, devin, dqw, dkw, deqf, ekvm, 0,
                                                                        eps, theta_scale);
            k_attn_kv<M><<<dim3(kHq / kAttnNr, kET), 256>>>(deqf, ekvv, deqg, deya, 0);
            k_attn_columns_kv<false, M><<<dim3(kHkv, kET), 256>>>(deqf, ekvv, deqg, nullptr, deyb, 0);
            CK(cudaGetLastError());
            const auto ya = to_host(deya, kET * kHq * kHd);
            const auto yb = to_host(deyb, kET * kHq * kHd);
            long nonfinite = 0;
            for (float v : ya) {
                if (!std::isfinite(v)) ++nonfinite;
            }
            std::printf("%-52s %8zu values, non-finite: %ld\n", (std::string("kv ") + name + " edge finite").c_str(),
                        ya.size(), nonfinite);
            g_bad += nonfinite;
            expect_bits(std::string("kv ") + name + " edge k_attn == k_attn_columns", ya.data(), yb.data(), ya.size());
        };
        run_edge(std::integral_constant<int, kKv8>{}, "kv8");
        run_edge(std::integral_constant<int, kKvK8V4>{}, "k8v4");
    }

    // 2. Raw indexer key ring + snapshot save/restore == legacy full raw buffer bitwise across chunks, wraparound,
    //    both k_idx_save_from_pass (with base < p0 and base >= p0) and k_idx_save_from_ring across rem = 1, 2, 3.
    {
        constexpr int N = 100;
        const std::vector<float> kraw = randn(N * kIdxHd, rng);
        const std::vector<float> knorm = randn(kIdxHd, rng, 0.3f, 1.0f);
        float *dkraw = to_dev(kraw), *dknorm = to_dev(knorm);
        __half *draw_full = dev_n<__half>(N * kIdxHd), *dpool_ref = dev_n<__half>((N / kIdxPool) * kIdxHd);
        __half *dring = dev_n<__half>(kIdxRawRing * kIdxHd), *dpool_got = dev_n<__half>((N / kIdxPool) * kIdxHd);
        __half* dsnap = dev_n<__half>(kIdxSnapKeys * kIdxHd);

        k_idx_store_raw<<<(N * kIdxHd + 255) / 256, 256>>>(dkraw, draw_full, 0, N);
        k_idx_pool<<<(N / kIdxPool + 3) / 4, 128>>>(draw_full, dknorm, dpool_ref, 0, N / kIdxPool, eps, theta_scale);
        CK(cudaGetLastError());

        // Cuts hit rem = 1 (5, 37), rem = 2 (18: p0=17 -> base=16 < p0!), rem = 3 (19: p0=18 -> base=16 < p0,
        // 55: ring save), and wrap the 32-entry ring. After each snapshot, clobber the ring and restore from dsnap.
        const int cuts[] = {0, 5, 17, 18, 19, 37, 55, 73, N};
        constexpr int n_cuts = static_cast<int>(sizeof(cuts) / sizeof(cuts[0])) - 1;
        for (int ci = 0; ci < n_cuts; ++ci) {
            const int p0 = cuts[ci], len = cuts[ci + 1] - cuts[ci], end = p0 + len;
            const int bs = p0 / kIdxPool, be = end / kIdxPool;
            if (be > bs) {
                k_idx_pool_ring<<<(be - bs + 3) / 4, 128>>>(dkraw + static_cast<size_t>(p0) * kIdxHd, dring, dknorm,
                                                            dpool_got, p0, bs, be - bs, eps, theta_scale);
            }
            const bool snap_pass = (end == 18 || end == 19 || end == 37);
            const bool snap_ring = (end == 5 || end == 55 || end == 73);
            if (snap_pass) {
                k_idx_save_from_pass<<<1, 256>>>(dkraw + static_cast<size_t>(p0) * kIdxHd, dring, dsnap, p0, end);
            }
            const int keep = std::min(len, kIdxRawRing);
            k_idx_store_ring<<<(keep * kIdxHd + 255) / 256, 256>>>(dkraw + static_cast<size_t>(p0) * kIdxHd, dring, p0,
                                                                   len);
            if (snap_ring) {
                k_idx_save_from_ring<<<1, 256>>>(dring, dsnap, end);
            }
            if (snap_pass || snap_ring) {
                const int rem = end & (kIdxPool - 1), base = end - rem;
                CK(cudaMemset(dring, 0x3c, kIdxRawRing * kIdxHd * sizeof(__half)));
                for (int r = 0; r < rem; ++r) {
                    CK(cudaMemcpy(dring + static_cast<size_t>((base + r) & kIdxRawMask) * kIdxHd,
                                  dsnap + static_cast<size_t>(r) * kIdxHd, kIdxHd * sizeof(__half),
                                  cudaMemcpyDeviceToDevice));
                }
            }
        }
        CK(cudaGetLastError());
        const std::vector<uint16_t> pref = to_host(reinterpret_cast<const uint16_t*>(dpool_ref), (N / kIdxPool) * kIdxHd);
        const std::vector<uint16_t> pgot = to_host(reinterpret_cast<const uint16_t*>(dpool_got), (N / kIdxPool) * kIdxHd);
        expect_bits("idx raw ring + snap restore == full raw", pgot.data(), pref.data(), pref.size());
        CK(cudaFree(dkraw));
        CK(cudaFree(dknorm));
        CK(cudaFree(draw_full));
        CK(cudaFree(dpool_ref));
        CK(cudaFree(dring));
        CK(cudaFree(dpool_got));
        CK(cudaFree(dsnap));
    }

    CK(cudaFree(dqg));
    CK(cudaFree(dkin));
    CK(cudaFree(dvin));
    CK(cudaFree(dqw));
    CK(cudaFree(dkw));
    CK(cudaFree(dqf));
    CK(cudaFree(dy_fp16));
    CK(cudaFree(dy_a));
    CK(cudaFree(dy_b));
    CK(cudaFree(dkc));
    CK(cudaFree(dvc));
    CK(cudaFree(dkq));
    CK(cudaFree(dvq));
    CK(cudaFree(dks));
    CK(cudaFree(dvs));
    CK(cudaFree(dvq4));
    CK(cudaFree(dvs4));
    CK(cudaFree(dkc2));
    CK(cudaFree(dvc2));
    CK(cudaFree(dkq2));
    CK(cudaFree(dvq2));
    CK(cudaFree(dks2));
    CK(cudaFree(dvs2));
    CK(cudaFree(dvq4_2));
    CK(cudaFree(dvs4_2));
}

static void check_kv_tiered(std::mt19937& rng) {
    using namespace q4x;
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1e7f, -2.0f / static_cast<float>(kNRot));
    const std::vector<float> qw = randn(kHd, rng, 0.3f, 1.0f);
    const std::vector<float> kw = randn(kHd, rng, 0.3f, 1.0f);

    // 1. Dense tiered (blocks 0..10 in slots 0..10): k_attn_prep_tiered, k_attn_keys_tiered,
    //    k_attn_dense_tiered, and k_attn_columns_tiered<false, M> must match untiered bitwise.
    {
        constexpr int T = 40;
        constexpr int n_blks = (T + kIdxPool - 1) / kIdxPool;
        Pool m;
        const float* dqg = m.to(randn(T * kHq * 2 * kHd, rng));
        const float* dkin = m.to(randn(T * kHkv * kHd, rng));
        const float* dvin = m.to(randn(T * kHkv * kHd, rng));
        const float *dqw = m.to(qw), *dkw = m.to(kw);
        float *dqf_ref = m.n<float>(T * kHq * kHd), *dqf_got = m.n<float>(T * kHq * kHd);
        float *dy_ref = m.n<float>(T * kHq * kHd), *dy_t1 = m.n<float>(T * kHq * kHd),
              *dy_t2 = m.n<float>(T * kHq * kHd);
        __half *dkc = m.n<__half>(T * kHkv * kHd), *dvc = m.n<__half>(T * kHkv * kHd);
        int8_t *dkq = m.n<int8_t>(T * kHkv * kHd), *dvq = m.n<int8_t>(T * kHkv * kHd);
        __half *dks = m.n<__half>(T * kHkv), *dvs = m.n<__half>(T * kHkv);
        uint32_t* dvq4 = m.n<uint32_t>(T * kHkv * kV4WordsPerHead);
        __half2* dvs4 = m.n<__half2>(T * kHkv * kV4GroupsPerHead);
        uint8_t* dblks = m.n<uint8_t>(static_cast<size_t>(n_blks) * kv_block_bytes(kKvFp16));
        uint8_t* dblks2 = m.n<uint8_t>(static_cast<size_t>(n_blks) * kv_block_bytes(kKvFp16));
        std::vector<int> wslots(n_blks);
        std::iota(wslots.begin(), wslots.end(), 0);
        const int* dws = m.to(wslots);

        auto run_dense = [&](auto mode_tag, const char* name) {
            constexpr int M = decltype(mode_tag)::value;
            KvMut kvm{dkc, dvc, dkq, dks, dvq, dvs, dvq4, dvs4};
            KvView kvv{dkc, dvc, dkq, dks, dvq, dvs, dvq4, dvs4};
            k_attn_prep_kv<M><<<dim3((kHq + kHkv + 7) / 8, T), 256>>>(dqg, dkin, dvin, dqw, dkw, dqf_ref, kvm, 0, eps,
                                                                      theta_scale);
            k_attn_kv<M><<<dim3(kHq / kAttnNr, T), 256>>>(dqf_ref, kvv, dqg, dy_ref, 0);

            k_attn_prep_tiered<M><<<dim3((kHq + kHkv + 7) / 8, T), 256>>>(dqg, dkin, dvin, dqw, dkw, dqf_got, dblks,
                                                                          dws, 0, 0, eps, theta_scale);
            k_attn_keys_tiered<M><<<T, kHkv * 32>>>(dkin, dvin, dkw, dblks2, dws, 0, 0, eps, theta_scale);
            k_attn_dense_tiered<M><<<dim3(kHq / kAttnNr, T), 256>>>(dqf_got, dblks, dqg, dy_t1, 0);
            k_attn_columns_tiered<false, M><<<dim3(kHkv, T), 256>>>(dqf_got, dblks2, dqg, nullptr, nullptr, dy_t2, 0);
            CK(cudaGetLastError());

            const auto yref = to_host(dy_ref, T * kHq * kHd);
            const auto yt1 = to_host(dy_t1, T * kHq * kHd);
            const auto yt2 = to_host(dy_t2, T * kHq * kHd);
            expect_bits(std::string("kv tiered ") + name + " dense == untiered", yt1.data(), yref.data(), yref.size());
            expect_bits(std::string("kv tiered ") + name + " cols+keys == untiered", yt2.data(), yref.data(),
                        yref.size());
        };
        run_dense(std::integral_constant<int, kKvFp16>{}, "fp16");
        run_dense(std::integral_constant<int, kKv8>{}, "kv8");
        run_dense(std::integral_constant<int, kKvK8V4>{}, "k8v4");
    }

    // 2. Sparse tiered with scrambled logical-block -> physical-slot mapping across all mod-4 tails.
    {
        constexpr int kSpPos = 2051, kSpT = 4, kSpN = kSpPos + kSpT;
        constexpr int kNBlks = (kSpN + kIdxPool - 1) / kIdxPool;  // 514 blocks
        Pool sp;
        const float* sqg = sp.to(randn(static_cast<size_t>(kSpT) * kHq * 2 * kHd, rng));
        const float* sq = sp.to(randn(static_cast<size_t>(kSpT) * kHq * kHd, rng));
        const float* sk = sp.to(randn(static_cast<size_t>(kSpN) * kHkv * kHd, rng));
        const float* sv = sp.to(randn(static_cast<size_t>(kSpN) * kHkv * kHd, rng));
        const float* skw = sp.to(kw);

        std::vector<int> blk_to_slot(kNBlks);
        std::iota(blk_to_slot.begin(), blk_to_slot.end(), 0);
        std::shuffle(blk_to_slot.begin(), blk_to_slot.end(), rng);
        const int* dws = sp.to(blk_to_slot);

        std::vector<int> sel(static_cast<size_t>(kSpT) * kIdxTopBlocks);
        std::vector<int> sel_slots(static_cast<size_t>(kSpT) * kIdxTopBlocks);
        std::vector<int> tail_slots(kSpT, 0);
        for (int c = 0; c < kSpT; ++c) {
            std::vector<int> all((kSpPos + c + 1) / kIdxPool);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            std::sort(all.begin(), all.begin() + kIdxTopBlocks);
            for (int i = 0; i < kIdxTopBlocks; ++i) {
                const int blk = all[i];
                sel[static_cast<size_t>(c) * kIdxTopBlocks + i] = blk;
                sel_slots[static_cast<size_t>(c) * kIdxTopBlocks + i] = blk_to_slot[blk];
            }
            const int tail = (kSpPos + c + 1) & (kIdxPool - 1);
            tail_slots[c] = tail > 0 ? blk_to_slot[(kSpPos + c) >> 2] : 0;
        }
        const int* dsel = sp.to(sel);
        const int* dsel_slots = sp.to(sel_slots);
        const int* dtail_slots = sp.to(tail_slots);

        __half *skc = sp.n<__half>(kSpN * kHkv * kHd), *svc = sp.n<__half>(kSpN * kHkv * kHd);
        int8_t *skq = sp.n<int8_t>(kSpN * kHkv * kHd), *svq = sp.n<int8_t>(kSpN * kHkv * kHd);
        __half *sks = sp.n<__half>(kSpN * kHkv), *svs = sp.n<__half>(kSpN * kHkv);
        uint32_t* svq4 = sp.n<uint32_t>(kSpN * kHkv * kV4WordsPerHead);
        __half2* svs4 = sp.n<__half2>(kSpN * kHkv * kV4GroupsPerHead);
        uint8_t* dblks = sp.n<uint8_t>(static_cast<size_t>(kNBlks) * kv_block_bytes(kKvFp16));
        float *sy_ref = sp.n<float>(kSpT * kHq * kHd), *sy_got = sp.n<float>(kSpT * kHq * kHd);

        auto run_sparse = [&](auto mode_tag, const char* name) {
            constexpr int M = decltype(mode_tag)::value;
            KvMut skvm{skc, svc, skq, sks, svq, svs, svq4, svs4};
            KvView skvv{skc, svc, skq, sks, svq, svs, svq4, svs4};
            k_attn_keys_kv<M><<<kSpN, kHkv * 32>>>(sk, sv, skw, skvm, 0, eps, theta_scale);
            k_attn_columns_kv<true, M><<<dim3(kHkv, kSpT), 256>>>(sq, skvv, sqg, dsel, sy_ref, kSpPos);

            k_attn_keys_tiered<M><<<kSpN, kHkv * 32>>>(sk, sv, skw, dblks, dws, 0, 0, eps, theta_scale);
            k_attn_columns_tiered<true, M><<<dim3(kHkv, kSpT), 256>>>(sq, dblks, sqg, dsel_slots, dtail_slots, sy_got,
                                                                      kSpPos);
            CK(cudaGetLastError());
            const auto yref = to_host(sy_ref, kSpT * kHq * kHd);
            const auto ygot = to_host(sy_got, kSpT * kHq * kHd);
            expect_bits(std::string("kv tiered ") + name + " sparse scrambled == untiered", ygot.data(), yref.data(),
                        yref.size());
        };
        run_sparse(std::integral_constant<int, kKvFp16>{}, "fp16");
        run_sparse(std::integral_constant<int, kKv8>{}, "kv8");
        run_sparse(std::integral_constant<int, kKvK8V4>{}, "k8v4");

        // 3. k_kv_gather + k_kv_scatter round-trip bitwise across all 3 block sizes.
        for (int mode : {kKvFp16, kKv8, kKvK8V4}) {
            const size_t blk_b = kv_block_bytes(mode);
            const int blk_u4 = static_cast<int>(blk_b / 16);
            constexpr int n_test = 17;
            std::vector<int> slots(kNBlks);
            std::iota(slots.begin(), slots.end(), 0);
            std::shuffle(slots.begin(), slots.end(), rng);
            slots.resize(n_test);
            const int* dslots = sp.to(slots);
            std::vector<uint8_t> init_data(static_cast<size_t>(kNBlks) * blk_b);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            for (uint8_t& b : init_data) b = static_cast<uint8_t>(byte_dist(rng));
            uint8_t* dpool_a = sp.to(init_data);
            uint8_t* dstage = sp.n<uint8_t>(static_cast<size_t>(n_test) * blk_b);
            uint8_t* dpool_b = sp.n<uint8_t>(static_cast<size_t>(kNBlks) * blk_b);
            CK(cudaMemset(dpool_b, 0, static_cast<size_t>(kNBlks) * blk_b));
            k_kv_gather<<<n_test, 256>>>(dpool_a, dstage, dslots, blk_u4);
            k_kv_scatter<<<n_test, 256>>>(dstage, dpool_b, dslots, blk_u4);
            CK(cudaGetLastError());
            const auto got_b = to_host(dpool_b, static_cast<size_t>(kNBlks) * blk_b);
            long mism = 0;
            for (int sl : slots) {
                for (size_t k = 0; k < blk_b; ++k) {
                    if (got_b[static_cast<size_t>(sl) * blk_b + k] != init_data[static_cast<size_t>(sl) * blk_b + k]) {
                        ++mism;
                    }
                }
            }
            std::printf("%-52s %8zu bytes, bitwise: %ld mismatches\n",
                        (std::string("kv tiered gather+scatter mode ") + std::to_string(mode)).c_str(),
                        static_cast<size_t>(n_test) * blk_b, mism);
            g_bad += mism;
        }
    }
}

// The index's scores as they were computed before a warp took several keys at a time: one pooled key a warp, one column
// a block, the query in shared memory. Every score must keep these bits. That kernel left it to the compiler which
// products to fuse; here its choice is written out as it was in the PTX (nvcc 12.8), and so is the order of
// qg_warp_sum. A later compiler then cannot change what the engine is compared with.
static __global__ void __launch_bounds__(256) k_idx_score_one_key(const float* iq, const __half* cache_pool,
                                                                  float* scores, int score_stride, int pos0,
                                                                  float inv_sqrt_hd) {
    using namespace q4x;
    __shared__ float sq[kIdxHq][kIdxHd];
    const int c = blockIdx.y;
    const float* qc = iq + static_cast<size_t>(c) * kIdxHq * kIdxHd;
    for (int i = threadIdx.x; i < kIdxHq * kIdxHd; i += blockDim.x) {
        sq[i / kIdxHd][i % kIdxHd] = qc[i];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int n_vis = (pos0 + c + 1) / kIdxPool;
    if (b >= n_vis) return;
    const uint2 raw = *reinterpret_cast<const uint2*>(cache_pool + static_cast<size_t>(b) * kIdxHd + lane * 4);
    const __half2* k2 = reinterpret_cast<const __half2*>(&raw);
    const float2 a0 = __half22float2(k2[0]);
    const float2 a1 = __half22float2(k2[1]);
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < kIdxHq; ++h) {
        const float* qh = sq[h] + lane * 4;
        float dot = __fmaf_rn(qh[0], a0.x, __fmul_rn(qh[1], a0.y));
        dot = __fmaf_rn(qh[3], a1.y, __fmaf_rn(qh[2], a1.x, dot));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffff, dot, o));
        if (lane == 0) sc = __fmaf_rn(fmaxf(dot, 0.0f), inv_sqrt_hd, sc);
    }
    if (lane == 0) scores[static_cast<size_t>(c) * score_stride + b] = sc;
}

// The index's scores for 1 to kIdxBatch columns at positions up to the end of 256K, against the kernel above. The whole
// of both buffers is compared, so a score written for a key that the column does not see yet counts too.
static void check_idx_score(std::mt19937& rng) {
    using namespace q4x;
    constexpr int kMaxKeys = 65536;
    constexpr int kMaxPos = kMaxKeys * kIdxPool;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(kIdxHd));
    Pool m;
    std::vector<float> q = randn(static_cast<size_t>(kIdxBatch) * kIdxHq * kIdxHd, rng);
    std::fill_n(q.begin() + 2 * kIdxHq * kIdxHd, kIdxHq * kIdxHd, 0.0f);  // a column whose scores are all 0
    std::vector<__half> keys(static_cast<size_t>(kMaxKeys) * kIdxHd);
    std::normal_distribution<float> nd;
    for (int b = 0; b < kMaxKeys; ++b) {
        // Most of them as pooled keys are; some are 0, and some so small that fp16 holds them as subnormals.
        const float scale = b % 97 == 5 ? 0.0f : b % 89 == 7 ? 1e-6f : 1.0f;
        for (int d = 0; d < kIdxHd; ++d) keys[static_cast<size_t>(b) * kIdxHd + d] = __float2half(scale * nd(rng));
    }
    const float* dq = m.to(q);
    const __half* dk = m.to(keys);
    const size_t n_scores = static_cast<size_t>(kIdxBatch) * kMaxKeys;
    float* got = m.n<float>(n_scores);
    float* want = m.n<float>(n_scores);
    unsigned* count = m.to(std::vector<unsigned>{0});
    auto run = [&](const std::string& what, const std::vector<int>& columns, const std::vector<int>& positions) {
        unsigned bad = 0;
        size_t cases = 0, values = 0;
        for (const int n : columns) {
            for (const int pos0 : positions) {
                if (pos0 + n > kMaxPos) continue;
                const int max_vis = (pos0 + n) / kIdxPool;
                // Only as much of each column's row as the position needs, and a few values behind it.
                const int stride = std::min(kMaxKeys, max_vis + 8);
                const size_t len = static_cast<size_t>(stride) * std::min(n + 1, kIdxBatch);
                CK(cudaMemsetAsync(got, 0xff, len * sizeof(float)));
                CK(cudaMemsetAsync(want, 0xff, len * sizeof(float)));
                if (max_vis > 0) {
                    k_idx_score_one_key<<<dim3((max_vis + 7) / 8, n), 256>>>(dq, dk, want, stride, pos0, inv_sqrt_hd);
                }
                launch_idx_score(dq, dk, got, stride, pos0, n, inv_sqrt_hd, 0);
                k_count_diff<<<static_cast<unsigned>((len + 255) / 256), 256>>>(
                    reinterpret_cast<const uint32_t*>(got), reinterpret_cast<const uint32_t*>(want), len, count);
                CK(cudaGetLastError());
                const unsigned now = to_host(count, 1)[0];
                if (now != bad) {
                    std::printf("  %s, %d columns at position %d: %u scores differ\n", what.c_str(), n, pos0,
                                now - bad);
                }
                bad = now;
                ++cases;
                for (int c = 0; c < n; ++c) values += (pos0 + c + 1) / kIdxPool;
            }
        }
        std::printf("%-52s %8zu scores in %zu launches, bitwise: %u mismatches\n", what.c_str(), values, cases, bad);
        g_bad += bad;
        CK(cudaMemset(count, 0, sizeof(unsigned)));
    };
    std::vector<int> all_columns(kIdxBatch), first_positions(600);
    std::iota(all_columns.begin(), all_columns.end(), 1);
    std::iota(first_positions.begin(), first_positions.end(), 0);
    run("k_idx_score, positions 0 to 599", {1, 2, 3, 4, 5, 6, 7, 12, 61, 64}, first_positions);
    run("k_idx_score, 1 to 64 columns", all_columns,
        {1, 2, 3, 4, 1023, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 6140, 8000, 32001, 131070, 200003, 262079});
    run("k_idx_score, the end of 256K", all_columns, {kMaxPos - 65, kMaxPos - 64, kMaxPos - 2, kMaxPos - 1});
}

// Threshold-filtered k_idx_topk exactness up to 256K (65,536 blocks) across random, ascending, descending,
// all-tied, -INFINITY, and exact n_cand+cnt==512/513 boundary distributions.
static void check_idx_topk_long(std::mt19937& rng) {
    using namespace q4x;
    constexpr int kMaxVis = 65536;
    constexpr int kCases = 6;  // random, ascending, descending, all-tied, -inf, boundary (cur_cand+cnt == 512/513)
    Pool m;
    std::vector<float> scores(static_cast<size_t>(kCases) * kMaxVis);
    std::uniform_real_distribution<float> dist(0.0f, 100.0f);
    for (int i = 0; i < kMaxVis; ++i) {
        scores[0 * kMaxVis + i] = dist(rng);
        scores[1 * kMaxVis + i] = static_cast<float>(i) * 0.01f;
        scores[2 * kMaxVis + i] = static_cast<float>(kMaxVis - i) * 0.01f;
        scores[3 * kMaxVis + i] = 42.0f;
        scores[4 * kMaxVis + i] = (i % 97 == 0) ? static_cast<float>(i) : -INFINITY;
        // Boundary: chunk 0 = 0..511 (thresh 0), chunk 1 has 500 winners (cur_cand=500), chunk 2 has 12 winners
        // (cur_cand+cnt == 512 exact), chunk 3 has 1 winner (cur_cand+cnt == 513 -> flush).
        if (i < 512) {
            scores[5 * kMaxVis + i] = static_cast<float>(i);
        } else if (i < 1024) {
            scores[5 * kMaxVis + i] = (i - 512 < 500) ? 1000.0f + static_cast<float>(i) : -1.0f;
        } else if (i < 1536) {
            scores[5 * kMaxVis + i] = (i - 1024 < 12) ? 2000.0f + static_cast<float>(i) : -1.0f;
        } else if (i < 2048) {
            scores[5 * kMaxVis + i] = (i == 1536) ? 3000.0f : -1.0f;
        } else {
            scores[5 * kMaxVis + i] = (i % 37 == 0) ? dist(rng) + 500.0f : -1.0f;
        }
    }
    const float* d_scores = m.to(scores);
    int* d_sel = m.n<int>(static_cast<size_t>(kCases) * kIdxTopBlocks);
    for (int n_vis : {513, 1025, 1537, 2048, 8192, kMaxVis}) {
        const int pos0 = n_vis * kIdxPool - 1;
        for (int c = 0; c < kCases; ++c) {
            k_idx_topk<<<1, kIdxTopBlocks>>>(d_scores + static_cast<size_t>(c) * kMaxVis, kMaxVis,
                                             d_sel + static_cast<size_t>(c) * kIdxTopBlocks, pos0);
        }
        CK(cudaGetLastError());
        const auto got = to_host(d_sel, static_cast<size_t>(kCases) * kIdxTopBlocks);
        std::vector<int> want(static_cast<size_t>(kCases) * kIdxTopBlocks);
        for (int c = 0; c < kCases; ++c) {
            const float* sc = scores.data() + static_cast<size_t>(c) * kMaxVis;
            std::vector<int> idx(n_vis);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + kIdxTopBlocks, idx.end(), [&](int a, int b) {
                return sc[a] > sc[b] || (sc[a] == sc[b] && a < b);
            });
            std::sort(idx.begin(), idx.begin() + kIdxTopBlocks);
            std::copy_n(idx.begin(), kIdxTopBlocks, want.begin() + static_cast<size_t>(c) * kIdxTopBlocks);
        }
        expect_bits("k_idx_topk n_vis=" + std::to_string(n_vis) + " (6 dists)", got.data(), want.data(), want.size());
    }
    // Microbenchmark: 64 sparse columns at n_vis = 65536 (256K).
    std::vector<float> batch(static_cast<size_t>(kIdxBatch) * kMaxVis);
    for (float& v : batch) v = dist(rng);
    const float* d_batch = m.to(batch);
    int* d_bsel = m.n<int>(static_cast<size_t>(kIdxBatch) * kIdxTopBlocks);
    const int pos_256k = (kMaxVis - kIdxBatch) * kIdxPool;
    k_idx_topk<<<kIdxBatch, kIdxTopBlocks>>>(d_batch, kMaxVis, d_bsel, pos_256k);
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int it = 0; it < 20; ++it) {
        k_idx_topk<<<kIdxBatch, kIdxTopBlocks>>>(d_batch, kMaxVis, d_bsel, pos_256k);
    }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("%-52s %.3f ms / 64 cols (%.3f ms / col)\n", "k_idx_topk bench @ 256K (65536 blks)", ms / 20.0f,
                ms / (20.0f * kIdxBatch));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

int main() {
    std::mt19937 rng(4321);
    {
        float* dr = dev_n<float>(1u << 23);
        k_rcp_table<<<(1 << 23) / 256, 256>>>(dr);
        CK(cudaGetLastError());
        g_rcp = to_host(dr, 1u << 23);
        CK(cudaFree(dr));
    }
    check_fns();
    check_pow();
    check_embed<akd::kQtQ5_K>("Q5_K", rng);
    check_hc(rng);
    check_gdn(rng);
    check_attn(rng);
    check_moe(rng);
    check_expert_act(rng);
    check_ple(rng);
    check_qsa(rng);
    check_expert_group<akd::kQtQ8_0>("Q8_0", rng);
    check_expert_group<akd::kQtQ4_K>("Q4_K", rng);
    check_expert_group<akd::kQtQ5_K>("Q5_K", rng);
    check_expert_group<akd::kQtQ6_K>("Q6_K", rng);
    check_expert_group<akd::kQtIQ4_XS>("IQ4_XS", rng);
    check_fused_hc(rng);
    check_mix<akd::kQtQ8_0>("Q8_0", rng);
    check_mix<akd::kQtQ6_K>("Q6_K", rng);
    check_attn_columns(rng);
    check_fused_handoff(rng);
    check_wait_clock();
    check_prediction(rng);
    check_fused_experts<akd::kQtQ8_0>("Q8_0", rng);
    check_fused_experts<akd::kQtQ4_K>("Q4_K", rng);
    check_fused_experts<akd::kQtQ5_K>("Q5_K", rng);
    check_fused_experts<akd::kQtQ6_K>("Q6_K", rng);
    check_fused_experts<akd::kQtIQ4_XS>("IQ4_XS", rng);
    check_gemms(rng);
    check_tc_q8_0(rng);
    check_rounds(rng);
    check_draft_input<akd::kQtQ5_K>("Q5_K", rng);
    check_draft_input<akd::kQtQ6_K>("Q6_K", rng);
    check_embed<akd::kQtQ6_K>("Q6_K", rng);
    check_draft_keys(rng);
    check_sampling(rng);
    check_kv_modes(rng);
    check_kv_tiered(rng);
    check_idx_topk_long(rng);
    check_idx_score(rng);
    if (g_bad == 0) {
        std::printf("OK: 0 failures\n");
        return 0;
    }
    std::printf("FAIL: %ld failures\n", g_bad);
    return 1;
}
