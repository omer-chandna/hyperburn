#pragma once

// How the GPU and the host hand a layer's routed experts to each other while the kernels of a whole token are queued
// (docs/specs/2026-12-25-hybrid-experts-design.md, "Decode pass"). Everything goes through one Handoff in pinned host
// memory, which the GPU reaches at the same address.
//
// Per MoE layer, on the compute stream:              the host:
//   k_hand_post   ids and activations, posted  ->    looks the experts up, writes the pointer table
//   k_hand_table  waits (A), takes the table   <-    table; then computes the experts missing in VRAM
//   the grouped expert kernels (null = skip); up to kFusedMaxCols columns they run the shared expert too
//   with one column, maybe k_predict (qwen4exp_lookahead.cuh)
//   k_hand_wait   waits (B)                    <-    outputs
//   k_hand_fetch  takes the CPU's outputs
// Up to kFusedMaxCols columns, k_router_post is the router and the post, and k_hand_finish everything from wait B to
// the end of the layer.
//
// One Handoff serves all layers. The kernels of a layer are queued behind those of the layer before it on one stream,
// so when the host sees `posted` for layer L, layer L - 1 has read its table and outputs for the last time. And the GPU
// posts layer L + 1 only after wait B of layer L, which ends when the host has read ids and activations of layer L for
// the last time.
//
// After an abort neither holds. The host stops at the next layer, but if a kernel gives up while the host serves a
// layer, later layers may post over the inputs it is reading. That is harmless: the host copies each id once and checks
// its range, the outputs computed from mixed activations are never used, and the call fails because `aborted` is set.
//
// Order: whoever writes data puts a fence between the data and the flag, and whoever sees the flag puts one before
// reading the data. Kernels read and write host memory with volatile accesses, which no cache of the GPU may serve.
//
// Flags hold the number of a layer. Numbers never repeat in an engine's life and waits compare for equality, so a flag
// left by an earlier pass, finished or failed, releases nothing.
//
// Giving up: `aborted` holds the number of the pass that was given up, by the host after an error or by a kernel that
// waited kHandWaitNs (WaitClock). Every wait of that pass then returns at once. A wait A that ends so leaves a table of
// nulls, and the later kernels only read and write the engine's own buffers: the pass runs to its end, with useless
// results.

#include <atomic>
#include <cstdint>

#include "qwen4exp_ops.cuh"

namespace q4x {

constexpr int kMaxCols = 16;                  // widest forward pass; up to this width the experts run in groups
constexpr int kMaxPairs = kMaxCols * kNUsed;  // (column, expert) pairs of such a pass, per layer
constexpr int kGroupMaxCols = 4;              // matches kFusedMaxCols: max columns sharing one VRAM expert group
constexpr unsigned long long kHandWaitNs = 1000000000ull;  // Windows resets a GPU that hangs for 2 s
// A wait looks at the timer every 3 to 20 us. The GPU's work for the display may come between two looks and take some
// ms. What is longer was no wait.
constexpr unsigned long long kLongestLookNs = 10000000ull;

// One unique VRAM-resident expert shared across 1..kGroupMaxCols columns of a verify pass (T <= kGroupMaxCols).
struct alignas(16) VramGroup {
    const uint8_t* ptr;
    uint8_t n;
    uint8_t pairs[kGroupMaxCols];
};

// A flag has a cache line of its own: one side polls it while the other writes elsewhere.
struct alignas(64) HandFlag {
    unsigned long long value;
    // Of `aborted`, set by a kernel: the layer whose wait was given up, how often that wait looked at the timer, the
    // longest step from one look to the next, and Handoff::jumps, to which the wait's own are yet to be added.
    unsigned long long by, looks;
    long long longest_ns;
    unsigned long long jumps;
};

struct Handoff {
    HandFlag posted;   // GPU -> host: ids, xq and xd of this layer are written
    HandFlag table;    // host -> GPU: ptrs of this layer is written
    HandFlag outputs;  // host -> GPU: out of this layer is written
    HandFlag aborted;  // either: this pass is given up
    alignas(64) unsigned long long idle_ns[2];  // GPU -> host: time spent in waits A and B since create
    unsigned long long jumps;  // GPU -> host: jumps in these waits (WaitClock), and the last of them
    long long jump_ns;

    // GPU -> host.
    alignas(64) int ids[kMaxPairs];        // column * 8 + k
    alignas(64) int8_t xq[kMaxCols * kD];  // the columns' q8_1 activations
    alignas(64) float xd[kMaxCols * kD / 32];
    // Host -> GPU, by pair.
    alignas(64) const uint8_t* ptrs[kMaxPairs];  // the expert's weights in VRAM, null = computed on the CPU
    alignas(64) int n_uniq;                      // unique VRAM experts for T <= kGroupMaxCols
    alignas(64) VramGroup uniq[kGroupMaxCols * kNUsed];
    alignas(64) float out[kMaxPairs * kD];       // the outputs of the null pairs
};

// Adds up how long a wait lasts from what the timer shows at each look. NVIDIA promises nothing about the timer, and a
// wait was once given up after 1 ms by the host's clock. Windows may also suspend the GPU for seconds, while it moves
// video memory for another program and the host goes on. So no step counts for more than kLongestLookNs, neither a jump
// of the timer, forwards or backwards, nor a suspension.
struct WaitClock {
    unsigned long long last;  // what the timer showed
    unsigned long long waited = 0, looks = 0;
    long long longest = 0;         // the longest step, negative if backwards
    unsigned long long jumps = 0;  // steps that no wait has: beyond kLongestLookNs, or backwards
    long long jump = 0;            // the last of them

    __host__ __device__ explicit WaitClock(unsigned long long now) : last(now) {}

    __host__ __device__ static unsigned long long size(long long step) {
        return step < 0 ? 0ull - static_cast<unsigned long long>(step) : static_cast<unsigned long long>(step);
    }

    __host__ __device__ void look(unsigned long long now) {
        const long long step = static_cast<long long>(now - last);
        const unsigned long long ns = size(step);
        last = now;
        ++looks;
        if (ns > size(longest)) longest = step;
        if (step < 0 || ns > kLongestLookNs) {
            ++jumps;
            jump = step;
        }
        waited += ns < kLongestLookNs ? ns : kLongestLookNs;
    }
};

// ---- Host side

// A flag's value. What was written before it was set is visible afterwards.
inline uint64_t hand_load(const HandFlag& f) {
    const uint64_t v = *static_cast<const volatile unsigned long long*>(&f.value);
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

// Sets a flag after everything written before. A full fence, because it also orders stores that bypass the caches.
inline void hand_store(HandFlag& f, uint64_t v) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *static_cast<volatile unsigned long long*>(&f.value) = v;
}

// ---- Kernels

namespace {

// Real time in ns, in steps of about 1 us, whatever the clock frequency.
__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Spins until `flag` of h holds `layer`; false if the pass was given up. One thread of a block. idle: the running total
// of wait `which` in device memory, copied to idle_ns; null if another block of the kernel keeps it.
__device__ bool hand_wait(Handoff* h, const HandFlag& flag, unsigned long long layer, unsigned long long pass,
                          unsigned long long* idle, int which) {
    const volatile unsigned long long* f = &flag.value;
    volatile HandFlag* aborted = &h->aborted;
    WaitClock clock(global_ns());
    bool ok = true;
    for (unsigned round = 1; *f != layer; ++round) {
        // Each access to host memory takes about 1 us, so look for the flag more often than for the rest.
        if (round % 4 != 1) continue;
        if (aborted->value == pass) {
            ok = false;
            break;
        }
        clock.look(global_ns());
        if (clock.waited > kHandWaitNs) {
            if (*f == layer) break;  // the host may have come since the look before the timer's
            aborted->by = layer;
            aborted->looks = clock.looks;
            aborted->longest_ns = clock.longest;
            aborted->jumps = static_cast<volatile Handoff*>(h)->jumps + clock.jumps;
            __threadfence_system();
            aborted->value = pass;
            ok = false;
            break;
        }
    }
    if (idle) {
        clock.look(global_ns());
        idle[which] += clock.waited;
        volatile Handoff* out = h;
        out->idle_ns[which] = idle[which];
        if (clock.jumps > 0) {
            out->jump_ns = clock.jump;
            out->jumps = out->jumps + clock.jumps;
        }
    }
    __threadfence_system();
    return ok;
}

// Copies n values to host memory. Threads 0..threads-1 of a block, this one t.
template <class T>
__device__ __forceinline__ void hand_copy(T* to, const T* from, int n, int t, int threads) {
    volatile T* out = to;
    for (int i = t; i < n; i += threads) out[i] = from[i];
}

// Sets a flag after everything the block has written. Block-wide.
__device__ __forceinline__ void hand_set(HandFlag& flag, unsigned long long layer) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *static_cast<volatile unsigned long long*>(&flag.value) = layer;
        __threadfence_system();
    }
}

// Posts T columns: the router's choices and the MoE input. One block of 256 threads.
__global__ void __launch_bounds__(256)
    k_hand_post(const int* ids, const int8_t* xq, const float* xd, Handoff* h, int T, unsigned long long layer) {
    const int t = threadIdx.x;
    hand_copy(h->ids, ids, T * kNUsed, t, 256);
    hand_copy(reinterpret_cast<int*>(h->xq), reinterpret_cast<const int*>(xq), T * kD / 4, t, 256);
    hand_copy(h->xd, xd, T * kD / 32, t, 256);
    hand_set(h->posted, layer);
}

// k_router and k_hand_post of T <= 7 columns: warps 0..T-1 route while the others copy the MoE input.
// One block of 256 threads.
__global__ void __launch_bounds__(256) k_router_post(const float* logits, int* ids, float* wts, const int8_t* xq,
                                                     const float* xd, Handoff* h, int T, unsigned long long layer) {
    const int t = threadIdx.x;
    const int route_threads = T * 32;
    if (t < route_threads) {
        route_column(logits, ids, wts, t >> 5);
    } else {
        const int copy_threads = 256 - route_threads;
        hand_copy(reinterpret_cast<int*>(h->xq), reinterpret_cast<const int*>(xq), T * kD / 4, t - route_threads,
                  copy_threads);
        hand_copy(h->xd, xd, T * kD / 32, t - route_threads, copy_threads);
    }
    __syncthreads();
    hand_copy(h->ids, ids, T * kNUsed, t, 256);
    hand_set(h->posted, layer);
}

// Wait A, then the layer's pointer table and deduplicated VRAM groups into device memory. One block of kMaxPairs threads.
__global__ void __launch_bounds__(kMaxPairs)
    k_hand_table(Handoff* h, const uint8_t** ptrs, VramGroup* groups, int* n_groups, int pairs,
                 unsigned long long layer, unsigned long long pass, unsigned long long* idle) {
    __shared__ bool ok;
    __shared__ int nu;
    if (threadIdx.x == 0) {
        ok = hand_wait(h, h->table, layer, pass, idle, 0);
        nu = ok ? *static_cast<const volatile int*>(&h->n_uniq) : 0;
        *n_groups = nu;
    }
    __syncthreads();
    const int p = threadIdx.x;
    if (p < pairs) ptrs[p] = ok ? static_cast<const uint8_t* const volatile*>(h->ptrs)[p] : nullptr;
    if (p < nu) {
        const volatile VramGroup& src = h->uniq[p];
        VramGroup dst{};
        dst.ptr = src.ptr;
        dst.n = src.n;
        for (int i = 0; i < kGroupMaxCols; ++i) dst.pairs[i] = src.pairs[i];
        groups[p] = dst;
    }
}

// Wait B. One thread.
__global__ void k_hand_wait(Handoff* h, unsigned long long layer, unsigned long long pass, unsigned long long* idle) {
    (void)hand_wait(h, h->outputs, layer, pass, idle, 1);
}

// The CPU's outputs into ybuf, for the pairs whose pointer is null. grid (kD / 256, pairs), 256 threads.
__global__ void __launch_bounds__(256) k_hand_fetch(const Handoff* h, const uint8_t* const* ptrs, float* ybuf) {
    if (ptrs[blockIdx.y]) return;
    const size_t i = static_cast<size_t>(blockIdx.y) * kD + blockIdx.x * 256 + threadIdx.x;
    ybuf[i] = static_cast<const volatile float*>(h->out)[i];
}

// k_hand_wait, k_hand_fetch, k_moe_reduce and k_hc_post of T columns. Every block waits for `outputs` itself, then
// reads the pairs whose pointer is null from host memory and the others from ybuf. The CPU's outputs are not copied to
// ybuf and the layer's output is not written, only its combine into R. grid (kD / 256, T), 256 threads.
__global__ void __launch_bounds__(256)
    k_hand_finish(Handoff* h, const uint8_t* const* ptrs, const float* ybuf, const float* w, const float* sh,
                  const float* sg, const float* inj, float* R, unsigned long long layer, unsigned long long pass,
                  unsigned long long* idle) {
    const size_t c = blockIdx.y;
    if (threadIdx.x == 0) {
        (void)hand_wait(h, h->outputs, layer, pass, blockIdx.x == 0 && c == 0 ? idle : nullptr, 1);
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    const volatile float* cpu = h->out;
    const size_t p0 = c * kNUsed;
    float y[kNUsed];
#pragma unroll
    for (int k = 0; k < kNUsed; ++k) y[k] = ptrs[p0 + k] ? ybuf[(p0 + k) * kD + i] : cpu[(p0 + k) * kD + i];
    const float o = moe_sum(y, w + p0, sh[c * kD + i], sg[c]);
#pragma unroll
    for (int s = 0; s < kHc; ++s) R[c * kDH + s * kD + i] = hc_combine(R[c * kDH + s * kD + i], o, inj[c * kHc + s]);
}

}  // namespace
}  // namespace q4x
