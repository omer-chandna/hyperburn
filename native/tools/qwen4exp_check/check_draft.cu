// The qwen4exp engine's draft layer (facts §3.10) with the weights of a real model, against the scalar reference
// R::draft_layer (native/core/ref/qwen4exp_ref.cpp). The engine reads a short prompt in three passes and makes a chain
// of drafts.
//
// First the caches that the prompt filled: the reference gets the trunk's residuals from the engine and nothing else.
// Then each draft by itself: the reference gets what the engine's draft started from, which is the h, the token and the
// cache entries of all positions before. It must not start from its own entries. They differ from the engine's in the
// last bits, as the two add in different orders, and the products, which quantize their inputs to 8 bits, make a
// hundred times more of that: enough to hide that attention misses a key. From equal entries the two agree to the last
// bits of a float.
//
// Unless such a bit decides how a value is rounded to 8 bits, which happens in one draft of several and moves the
// logits by 1e-2. The reference therefore notes which distinct 32-value blocks have a value that close to the middle
// between two steps, about a dozen in a draft (a vector the GPU quantizes once, such as emb across streams or cur
// across projections, counts as one tie). If a draft differs, it must agree with one or two of these rounded the other
// way. No mistake can be undone like that.
//
// An error is the root mean square of the differences over that of the values. None of this can tell whether the output
// mixer is the fused kind or the other (§3.2), which differ in the last bits only. So its output must equal, bit by bit,
// what the engine's mixer of the right kind makes of the same residual, and not what the other makes; check_ops.cu
// compares both kinds with the reference.
//
// This program contains the engine: it needs what the engine keeps to itself. Exit code 1 on any failure. Build with
// --use_fast_math, see CONTRIBUTING.md ("Kernel bit-equality checks"), and give it every shard of the model.
#include "engines/qwen4exp/qwen4exp_cuda.cu"

#include "qwen4exp_ref.h"
#include "quant_ref.h"

#include <mutex>

namespace R = akd::ref::q4x;

constexpr double kFillTolerance = 3e-3, kDraftTolerance = 1e-5;
constexpr double kTie = 1e-4;  // steps from the middle; the two differ by a few 1e-5

// The GPU's reciprocal of 1.m for every mantissa m, which quantizing uses.
static __global__ void k_rcp_table(float* out) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__uint_as_float(0x3f800000u | m)));
    out[m] = r;
}

namespace {

int g_bad = 0;

void need(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "%s failed: %s\n", what, hyperburn_last_error());
    std::exit(1);
}

// Host reads of the shards. A queued read is done when it is submitted.
struct Files {
    std::vector<std::ifstream> in;
    std::vector<hyperburn_read_done> done;
    std::mutex lock;

    hyperburn_status read(int32_t file, uint64_t offset, uint64_t len, void* dst) {
        in[file].clear();
        in[file].seekg(static_cast<std::streamoff>(offset));
        in[file].read(static_cast<char*>(dst), static_cast<std::streamsize>(len));
        return in[file] ? HYPERBURN_OK : HYPERBURN_ERR_IO;
    }
};

Files& files_of(void* ctx) { return *static_cast<Files*>(ctx); }

hyperburn_host_io host_io(Files* files) {
    hyperburn_host_io io{};
    io.ctx = files;
    io.read_at = [](void* ctx, int32_t file, uint64_t offset, uint64_t len, void* dst) {
        const std::lock_guard<std::mutex> hold(files_of(ctx).lock);
        return files_of(ctx).read(file, offset, len, dst);
    };
    io.submit = [](void* ctx, int32_t file, uint64_t offset, uint64_t len, void* dst, uint64_t tag) {
        const std::lock_guard<std::mutex> hold(files_of(ctx).lock);
        files_of(ctx).done.push_back({tag, files_of(ctx).read(file, offset, len, dst)});
        return HYPERBURN_OK;
    };
    io.poll = [](void* ctx, int32_t, hyperburn_read_done* done, int32_t cap, int32_t* n) {
        const std::lock_guard<std::mutex> hold(files_of(ctx).lock);
        std::vector<hyperburn_read_done>& all = files_of(ctx).done;
        *n = static_cast<int32_t>(std::min<size_t>(all.size(), cap));
        std::copy_n(all.begin(), *n, done);
        all.erase(all.begin(), all.begin() + *n);
        return HYPERBURN_OK;
    };
    io.cancel = [](void*) {};
    return io;
}

// The draft layer's weights, read from the files, and its products as the engine computes them for a tensor's type.
struct FileWeights : R::DraftWeights {
    const Header& h;
    Files& files;
    std::string layer;
    const std::vector<float>& rcp;
    int draft_rows;
    mutable std::map<std::string, std::vector<uint8_t>> data;
    // Distinct 32-value blocks + lane close to a tie since `seen_ties` was cleared; indices `flip1`/`flip2` are rounded
    // the other way everywhere that exact vector is quantized (the GPU quantizes emb and cur once and reuses them).
    mutable std::vector<std::array<uint32_t, 33>> seen_ties;
    int flip1 = -1, flip2 = -1;
    mutable std::string flipped;

    FileWeights(const Header& header, Files& f, int n, const std::vector<float>& r, int rows)
        : h(header), files(f), layer("blk." + std::to_string(n) + "."), rcp(r), draft_rows(rows) {}

    const Tensor& tensor(const std::string& name) const {
        return h.tensors.at((name == "output" ? name : layer + name) + ".weight");
    }

    const uint8_t* bytes(const std::string& name, int expert = 0) const {
        std::vector<uint8_t>& d = data[name + "#" + std::to_string(expert)];
        if (d.empty()) {
            const Tensor& t = tensor(name);
            const uint64_t n = tensor_bytes(t) / (t.dims.size() == 3 ? t.dims[2] : 1);
            d.resize(n);
            need(files.read(t.file, t.offset + n * expert, n, d.data()) == HYPERBURN_OK, name.c_str());
        }
        return d.data();
    }

    const float* vec(const char* name) const override { return reinterpret_cast<const float*>(bytes(name)); }

    void flip_tie(const float* x, int8_t* q, int K) const {
        for (int b = 0; b < K; b += 32) {
            float largest = 0.f;
            for (int i = b; i < b + 32; ++i) largest = std::fmax(largest, std::fabs(x[i]));
            for (int i = b; i < b + 32 && largest > 0.f; ++i) {
                const double steps = x[i] * 127.0 / largest, below = std::floor(steps);
                if (std::fabs(steps - below - 0.5) > kTie) continue;
                std::array<uint32_t, 33> key{};
                std::memcpy(key.data(), x + b, 32 * sizeof(uint32_t));
                key[32] = static_cast<uint32_t>(i - b);
                int id = -1;
                for (size_t k = 0; k < seen_ties.size(); ++k) {
                    if (seen_ties[k] == key) {
                        id = static_cast<int>(k);
                        break;
                    }
                }
                const bool fresh = id < 0;
                if (fresh) {
                    id = static_cast<int>(seen_ties.size());
                    seen_ties.push_back(key);
                }
                if (id != flip1 && id != flip2) continue;
                const int other = static_cast<int>(2 * below + 1) - q[i];
                if (fresh) {
                    if (!flipped.empty()) flipped += "; ";
                    flipped += std::to_string(steps) + " taken for " + std::to_string(other) + ", not " +
                               std::to_string(q[i]);
                }
                q[i] = static_cast<int8_t>(other);
            }
        }
    }

    void mul(const char* name, const float* x, float* y, int expert) const override {
        const Tensor& t = tensor(name);
        const int code = akd::qt_code(t.type), K = static_cast<int>(t.dims[0]);
        const int all = t.dims.size() > 1 ? static_cast<int>(t.dims[1]) : 1;
        const int rows = std::string(name) == "output" ? std::min(all, draft_rows) : all;
        const uint8_t* w = bytes(name, expert);
        const uint64_t row = akd::qt_bytes(code, K);
        const bool floats = code == akd::kQtF32 || code == akd::kQtBF16;
        std::vector<int8_t> q(K);
        std::vector<float> d(K / 32);
        if (!floats) {
            akd::ref::quantize_q8_1_ll(x, q.data(), d.data(), K, rcp.data());
            flip_tie(x, q.data(), K);
        }
        const bool s32 = t.dims.size() < 3 && code == akd::kQtQ8_0;
        const auto part = [&](int from, int to) {
            for (int r = from; r < to; ++r) {
                y[r] = floats ? akd::ref::fgemv_dot(code, w + r * row, x, K)
                       : s32  ? akd::ref::qgemv_q8_0_s32_dot(w + r * row, q.data(), d.data(), K)
                              : akd::ref::qgemv_ll_dot(code, w + r * row, q.data(), d.data(), K);
            }
        };
        const int n = rows < 256 ? 1 : 8;
        std::vector<std::thread> threads;
        for (int i = 0; i < n; ++i) threads.emplace_back(part, rows * i / n, rows * (i + 1) / n);
        for (std::thread& th : threads) th.join();
    }
};

template <class T>
std::vector<T> from_gpu(const T* p, size_t n) {
    std::vector<T> v(n);
    need(ck(cudaDeviceSynchronize()) == AK_OK, "waiting for the GPU");
    need(ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)) == AK_OK, "copying from the GPU");
    return v;
}

std::vector<float> floats_of(const __half* p, size_t n) {
    const std::vector<__half> h = from_gpu(p, n);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]);
    return f;
}

double error_of(const float* got, const float* want, size_t n) {
    double diff = 0, size = 0;
    for (size_t i = 0; i < n; ++i) {
        diff += std::pow(static_cast<double>(got[i]) - want[i], 2);
        size += std::pow(static_cast<double>(want[i]), 2);
    }
    return std::sqrt(diff / size);
}

void compare(const std::string& what, const float* got, const float* want, size_t n, double tolerance) {
    const double err = error_of(got, want, n);
    const bool ok = err <= tolerance;
    std::printf("%-28s error %.2e (at most %.0e)%s\n", what.c_str(), err, tolerance, ok ? "" : "  FAILED");
    if (!ok) ++g_bad;
}

}  // namespace

int main(int argc, char** argv) {
    // The beginning of the first prompt of bench/data/qwen4_35b_reference.json.
    const std::vector<int32_t> text = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 8678, 198, 2523,
        513, 264, 10631, 10505};
    constexpr int kFirst = kMaxCols, kDrafts = 3, kKv = kHkv * kHd;
    const int n = static_cast<int>(text.size());
    if (argc < 2) {
        std::fprintf(stderr, "usage: check_draft <shard 1> [<shard 2> ...]\n");
        return 1;
    }
    Files files;
    for (int i = 1; i < argc; ++i) files.in.emplace_back(argv[i], std::ios::binary);
    const hyperburn_host_io io = host_io(&files);
    hyperburn_placement pl{};
    pl.vram_expert_bytes = 1ull << 30;
    pl.files = argv + 1;
    pl.n_files = argc - 1;
    const hyperburn_engine_desc& desc = hyperburn_qwen4exp_cuda_desc();

    // The draft layer's missing experts on the CPU, or copied to the GPU, there also with the smallest buffers: the
    // draft experts of some files are too large for the VRAM cache and go through these (uncached_experts).
    struct Setting {
        int compute, pf_cols;
    };
    for (const auto& [compute, pf_cols] : {Setting{1, kPfColsDefault}, Setting{0, kPfColsDefault}, Setting{0, 1}}) {
        std::array<int32_t, kTCount> t{};
        for (int i = 0; i < kTCount; ++i) t[i] = kTunables[i].def;
        t[kTExpertCompute] = compute;
        t[kTPfCols] = pf_cols;
        t[kTSnapshotSlots] = 0;
        t[kTKvMode] = kKvFp16;  // check_draft reads fp16 L.kc / L.vc directly against the scalar fp16 reference
        hyperburn_engine* eng = nullptr;
        hyperburn_model_info info{};
        need(desc.create(argv[1], 64, t.data(), &pl, &io, &eng, &info) == HYPERBURN_OK, "create");
        Q4Engine& e = *E(eng);
        const int rows = draft_rows(e);

        // The prompt, in three passes: h of a later one's first column is a state.
        std::vector<float> h;
        const auto keep_h = [&](int columns) {
            const std::vector<float> R = from_gpu(e.b.R, static_cast<size_t>(columns) * kDH);
            h.insert(h.end(), R.begin(), R.end());
        };
        std::array<int32_t, kMaxCols> next{};
        std::array<Draft, kMaxCols> drafts{};
        need(desc.prefill(eng, text.data(), 1, 0, nullptr, 0, next.data(), nullptr) == HYPERBURN_OK, "prefill");
        keep_h(1);
        need(desc.forward(eng, text.data() + 1, kFirst - 1, 1, next.data()) == HYPERBURN_OK, "forward");
        keep_h(kFirst - 1);
        need(desc.forward(eng, text.data() + kFirst, n - kFirst, kFirst, next.data()) == HYPERBURN_OK, "forward");
        keep_h(n - kFirst);
        // Chains of one, two and three drafts, for what each draft leaves behind.
        struct Left {
            std::vector<float> logits, h_next;
        };
        std::array<Left, kDrafts> made;
        const int32_t first = next[n - kFirst - 1];
        for (int i = 0; i < kDrafts; ++i) {
            std::vector<float> logits(e.m.cfg.vocab);
            int count = 0;
            need(draft_chain(e, first, 0, i + 1, 0.f, drafts.data(), logits.data(), &count) == AK_OK, "draft_chain");
            const auto of_last = logits.begin() + static_cast<std::ptrdiff_t>(i) * rows;
            made[i] = {{of_last, of_last + rows}, from_gpu(e.b.mtp_next, kDH)};
        }
        const std::vector<float> mixed = from_gpu(e.b.cur, kD);
        bool same[2];
        for (const bool fused : {false, true}) {
            const DraftMats& d = e.m.draft;
            need(hc_mix(e, e.b.mtp_next, d.head_norm, d.head_down, d.head_up, fused, nullptr, 1) == AK_OK, "hc_mix");
            same[fused] = from_gpu(e.b.cur, kD) == mixed;
        }
        const Layer& L = *e.m.draft_layer();
        const int all = n + kDrafts;
        const std::vector<float> kc = floats_of(L.kc, static_cast<size_t>(all) * kKv);
        const std::vector<float> vc = floats_of(L.vc, static_cast<size_t>(all) * kKv);
        const std::vector<float> raw = floats_of(L.idx_k_raw, static_cast<size_t>(all) * kIdxHd);
        const std::vector<float> pooled = floats_of(L.idx_k_pool, static_cast<size_t>(all / kIdxPool) * kIdxHd);

        float* table = nullptr;
        need(ck(cudaMalloc(&table, sizeof(float) << 23)) == AK_OK, "cudaMalloc");
        k_rcp_table<<<(1 << 23) / 256, 256>>>(table);
        const std::vector<float> rcp = from_gpu(table, size_t{1} << 23);
        cudaFree(table);

        Header header;
        need(parse_all(argv[1], &pl, &header) == AK_OK, "reading the header");
        FileWeights w(header, files, e.m.cfg.n_layers, rcp, rows);
        R::DraftCache cache;
        std::vector<float> emb(kD), after(kDH), want(rows);
        const auto step = [&](int32_t token, const float* before, bool draft) {
            akd::ref::dequant_row(e.m.embd_code, e.embd.row(token), emb.data(), kD);
            R::draft_layer(w, cache, emb.data(), before, e.m.cfg.eps, e.m.cfg.theta_scale,
                           draft ? after.data() : nullptr, draft ? want.data() : nullptr, R::libm());
        };
        std::printf("expert_compute %d, pf_cols %d\n", compute, pf_cols);
        const std::vector<float> zeros(kDH);
        for (int p = 0; p < n; ++p) step(text[p], p == 0 ? zeros.data() : &h[static_cast<size_t>(p - 1) * kDH], false);
        compare("filled keys", kc.data(), cache.k.data(), cache.k.size(), kFillTolerance);
        compare("filled values", vc.data(), cache.v.data(), cache.v.size(), kFillTolerance);
        compare("filled indexer keys", raw.data(), cache.idx_raw.data(), cache.idx_raw.size(), kFillTolerance);
        compare("filled pooled keys", pooled.data(), cache.idx_pooled.data(), cache.idx_pooled.size(), kFillTolerance);

        for (int i = 0; i < kDrafts; ++i) {
            const std::string name = "draft " + std::to_string(i + 1) + ", ";
            const size_t pos = static_cast<size_t>(n + i), blocks = pos / kIdxPool;
            const auto agrees = [&](int f1, int f2 = -1) {
                cache.k.assign(kc.begin(), kc.begin() + pos * kKv);
                cache.v.assign(vc.begin(), vc.begin() + pos * kKv);
                cache.idx_raw.assign(raw.begin(), raw.begin() + pos * kIdxHd);
                cache.idx_pooled.assign(pooled.begin(), pooled.begin() + blocks * kIdxHd);
                w.seen_ties.clear();
                w.flipped.clear();
                w.flip1 = f1;
                w.flip2 = f2;
                step(i == 0 ? first : drafts[i - 1].token, i == 0 ? &h[(pos - 1) * kDH] : made[i - 1].h_next.data(),
                     true);
                return error_of(made[i].h_next.data(), after.data(), kDH) <= kDraftTolerance &&
                       error_of(made[i].logits.data(), want.data(), rows) <= kDraftTolerance;
            };
            if (!agrees(-1)) {
                const int ties = static_cast<int>(w.seen_ties.size());
                bool ok = false;
                for (int f1 = 0; f1 < ties && !ok; ++f1) ok = agrees(f1);
                for (int f1 = 0; f1 < ties && !ok; ++f1) {
                    agrees(f1);
                    if (error_of(&kc[pos * kKv], &cache.k[pos * kKv], kKv) > kDraftTolerance) continue;
                    const int ties2 = static_cast<int>(w.seen_ties.size());
                    for (int f2 = f1 + 1; f2 < ties2 && !ok; ++f2) ok = agrees(f1, f2);
                }
                if (!ok) agrees(-1);  // for the errors below
                std::printf("%s%d values close to a tie, %s\n", name.c_str(), ties,
                            ok ? w.flipped.c_str() : "none decides");
            }
            compare(name + "logits", made[i].logits.data(), want.data(), rows, kDraftTolerance);
            compare(name + "residual", made[i].h_next.data(), after.data(), kDH, kDraftTolerance);
            compare(name + "key", &kc[pos * kKv], &cache.k[pos * kKv], kKv, kDraftTolerance);
            compare(name + "value", &vc[pos * kKv], &cache.v[pos * kKv], kKv, kDraftTolerance);
            compare(name + "indexer key", &raw[pos * kIdxHd], &cache.idx_raw[pos * kIdxHd], kIdxHd, kDraftTolerance);
            if (cache.idx_pooled.size() > blocks * kIdxHd) {
                compare(name + "pooled key", &pooled[blocks * kIdxHd], &cache.idx_pooled[blocks * kIdxHd], kIdxHd,
                        kDraftTolerance);
            }
            const int32_t token = static_cast<int32_t>(std::max_element(want.begin(), want.end()) - want.begin());
            std::printf("%stoken %d, by the reference %d\n", name.c_str(), drafts[i].token, token);
            if (drafts[i].token != token) ++g_bad;
        }
        const bool right = same[true] && !same[false];
        std::printf("output mixer: %s\n", right ? "fused" : "not the fused kind  FAILED");
        if (!right) ++g_bad;
        desc.destroy(eng);
    }
    std::printf(g_bad == 0 ? "OK: 0 failures\n" : "FAIL: %d failures\n", g_bad);
    return g_bad == 0 ? 0 : 1;
}
