#pragma once

// CPU matrix-vector products and activation for the routed experts, equal bit for bit to the GPU's: the products to
// qgemv_ll_rows_mc (native/cuda/qgemv.cuh) and its scalar reference akd::ref::qgemv_ll_dot
// (native/core/ref/quant_ref.cpp), the activation to k_swiglu_expert (native/engines/qwen4exp/qwen4exp_ops.cuh).
//
// What the products' bits depend on, and every version here keeps (names as in qgemv.cuh):
//   - A row is a set of "calls". A call sums the integer products of a few weights and activations exactly, then
//     combines them with the block's scales in float, with fixed fused and unfused steps.
//   - Q4_K, Q5_K and Q6_K have 16 calls per super-block of 256 values, IQ4_XS 8. A row has 16 accumulators ("lanes").
//     Super-block b feeds lanes 8 (b & 1) + t, t in [0, 8): calls 2t, then 2t + 1 (IQ4_XS: call t), in super-block
//     order.
//   - Q8_0 has 4 calls per block of 32 values and 32 lanes: block b feeds lanes 4 (b % 8) + t.
//   - A row's result is an xor reduction over its lanes: every lane l becomes p[l] + p[l ^ o], for o = 16 (Q8_0 only),
//     8, 4, 2, 1.
//
// Each instruction set has its own file, compiled with its own flags, and its own namespace. A file built for AVX must
// not emit a function that another file could be linked to, so everything shared here is `static` or a constant, and
// the AVX files keep their helpers in anonymous namespaces and call no inline library function.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace torsion::cpu {

enum class Isa { Scalar = 0, Avx2 = 1, Avx512 = 2 };

// The fastest version this CPU and OS can run. Safe to call from any thread.
Isa best_isa();

// Whether gemv takes weights of this format code.
bool is_expert_format(int code);

// Two super-blocks (512 values) of activations, arranged as the kernels read them. Filled by prepare_acts; the same for
// every weight format, so gate and up (and all experts of one column) share it.
//
// For Q4_K, Q5_K and Q6_K a value stands at the lane of its call: element l of a [16] belongs to lane l, and so do
// bytes 4l .. 4l + 3 of a [64]. A lane gets two calls of a super-block, 2t and 2t + 1, which have the same scales. Each
// has 8 products with low nibbles and 8 with high nibbles, that is 4 bytes twice. So the first indices below are
//   [low, high nibbles][call 2t, call 2t + 1][first, last 4 of the 8 values].
struct alignas(64) ActBlock {
    // Q4_K, Q5_K, where low nibbles belong to 32-value blocks 0, 2, 4, 6 and high nibbles to 1, 3, 5, 7. sum and d: the
    // sum of the 8 activations and their block's scale.
    int8_t x_k4[2][2][2][64];
    float sum_k4[2][2][16];
    float d_k4[2][16];
    // Q6_K. bias: kBiasedZero - 32 * (the sum of the 8 activations), because the weights are taken 32 too large.
    int8_t x_k6[2][2][2][64];
    int32_t bias_k6[2][2][16];
    float d_k6[2][16];
    // Q8_0: sums of the activations 8i .. 8i + 7.
    int32_t sum8[64];
    // IQ4_XS: activations of the low nibbles of blocks 0-3, the high nibbles of 0-3, then the same for blocks 4-7, for
    // each super-block; and each block's sum.
    int8_t x_iq4[512];
    int32_t sum32[16];
};

// The bits of 12,582,912.0f (1.5 * 2^23). For an integer |s| < 2^22, the float with the bits kBiasedZero + s is
// kBiasedZeroFloat + s. So one FMA gives the float of s * f, exactly, for an integer f with |f| <= 128 and
// |s * f| < 2^24: fms(biased, f, kBiasedZeroFloat * f). A zero comes out as +0, as from an integer.
static constexpr int32_t kBiasedZero = 0x4B400000;
static constexpr float kBiasedZeroFloat = 12582912.0f;

// out[0 .. (K / 256 + 1) / 2) from q8_1 activations xq[K] in [-127, 127] with scales xd[K / 32]. K: a multiple of 256.
// An odd last super-block is followed by zeros.
void prepare_acts(const int8_t* xq, const float* xd, int K, ActBlock* out);

// y[r] = (row r of W) . x for r in [row0, row1); y is indexed by row, so ranges of one matrix can run on different
// threads. code: kQtQ8_0, kQtQ4_K, kQtQ5_K, kQtQ6_K or kQtIQ4_XS (native/cuda/qtypes.h); any other code does nothing.
// W: the whole matrix in GGUF block layout, any alignment, finite scales. xq, xd: the activations `acts` was made from.
// The caller checks that the CPU has `isa`. No allocation, no global state.
void gemv(Isa isa, int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y,
          int row0, int row1, int K);

// The most columns gemv_cols takes.
constexpr int kMaxGemvCols = 16;

// gemv for nc columns, 1 to kMaxGemvCols: acts[c], xq[c] and xd[c] are column c's activations, y[c] its result. The
// bits are those of nc calls of gemv, but every weight is read from memory once, and the K-quants are decoded once.
void gemv_cols(Isa isa, int code, const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq,
               const float* const* xd, float* const* y, int nc, int row0, int row1, int K);

// up * silu(gate) in q8_1 form, as core/expert_act.h defines it. gate, up: n finite values, n a multiple of 32, any
// alignment. q[n] gets the values, in [-127, 127], and d[n / 32] the scales. A scale of 65,520 or more is beyond fp16
// and stored as infinity; if a product overflows, its block's values are all 0. The caller checks that the CPU has
// `isa`. No allocation, no global state.
void expert_swiglu_quant(Isa isa, const float* gate, const float* up, int8_t* q, float* d, int n);

// One version per instruction set, with the contracts above. avx2 and avx512 exist only where TORSION_CPU_X86 is
// defined.
namespace scalar {
void gemv_cols(int code, const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq,
               const float* const* xd, float* const* y, int nc, int row0, int row1, int K);
void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n);
}
namespace avx2 {
void gemv_cols(int code, const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq,
               const float* const* xd, float* const* y, int nc, int row0, int row1, int K);
void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n);
}
namespace avx512 {
void gemv_cols(int code, const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq,
               const float* const* xd, float* const* y, int nc, int row0, int row1, int K);
void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n);
}

// ggml's kvalues_iq4nl: the weight an IQ4_XS nibble stands for.
static constexpr int8_t kIq4Values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

static inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// The 6-bit scales and mins of a Q4_K / Q5_K super-block's eight 32-value blocks (get_scale_min_k4): byte i, counted
// from the lowest, belongs to block i. Integers, not arrays: a vector load of bytes just stored in pieces stalls.
struct ScalesK4 {
    uint64_t scale, min;
};

// `packed` is the super-block's 12-byte scales field; all targets are little-endian.
static inline ScalesK4 unpack_scales_k4(const uint8_t* packed) {
    const uint32_t a = load_u32(packed), b = load_u32(packed + 4), c = load_u32(packed + 8);
    const uint64_t scale_4_7 = (c & 0x0f0f0f0fu) | (((a >> 6) & 0x03030303u) << 4);
    const uint64_t min_4_7 = ((c >> 4) & 0x0f0f0f0fu) | (((b >> 6) & 0x03030303u) << 4);
    return {(a & 0x3f3f3f3fu) | (scale_4_7 << 32), (b & 0x3f3f3f3fu) | (min_4_7 << 32)};
}

}  // namespace torsion::cpu
