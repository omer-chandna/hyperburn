// The worker pool of expert_pool.h, and its C entry points of hyperburn/cpu.h.
//
// Jobs with the same expert form a group, so that its weights are read and decoded once for up to kMaxGemvCols columns.
// An expert with more columns gives several groups. They follow each other, and so find its weights in the L3 cache, if
// its jobs do.
//
// A batch is cut into pieces, numbered: first the columns to prepare, then a few rows each of the gate and up products
// of all groups, then of their down products. Threads claim pieces in this order by counting `unclaimed_` down, and
// count the finished ones in `finished_`. There is no barrier in between: a gate or up piece waits until its columns
// are `ready`. Whoever finishes the last such piece of a group computes the activations of its jobs one by one, and a
// down piece that comes early helps and then waits for the rest. These waits end, because a thread waits only for
// pieces of earlier kinds, which have all been claimed before its own, and for activations under way, which wait for
// nothing.
//
// `unclaimed_` is also what publishes a batch, and there is no other sign of a new one:
//   - run fills in the batch, then stores the number of pieces (release). A claim (acquire) that gets a piece reads that
//     store or a claim after it, so the thread sees the batch.
//   - run returns only when all pieces are finished, so the batch stands still for as long as anyone holds a piece.
//     Without a piece no thread may look at it.
//   - A worker that comes late, even one that read a positive count of an earlier batch, claims either nothing or a
//     piece of the current batch. Nobody waits for a worker that holds no piece.

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE  // pthread_setaffinity_np, sched_getcpu, CPU_SET
#endif

#include "cpu/expert_pool.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "core/error.h"
#include "cpu/expert_kernels.h"
#include "hyperburn/cpu.h"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#elif defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>

#include <cstdio>
#endif

namespace hyperburn::cpu {
namespace {

// ---- Physical cores: none are listed where threads cannot be pinned, and pinning may fail without harm.

#if defined(_WIN32)

using Core = GROUP_AFFINITY;
using Cpu = PROCESSOR_NUMBER;

// The cores this process may use, fastest kind first.
std::vector<Core> physical_cores() {
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);
    std::vector<char> buffer(size);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (size == 0 || !GetLogicalProcessorInformationEx(RelationProcessorCore, info, &size)) return {};
    // Both masks are 0 for a process in several processor groups, which then has no mask to respect.
    DWORD_PTR allowed = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system)) allowed = 0;

    std::vector<std::pair<int, Core>> found;
    for (DWORD at = 0; at < size;) {
        info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
        Core core = {};
        core.Group = info->Processor.GroupMask[0].Group;
        core.Mask = info->Processor.GroupMask[0].Mask;
        if (allowed != 0) core.Mask &= allowed;
        if (core.Mask != 0) found.emplace_back(info->Processor.EfficiencyClass, core);
        at += info->Size;
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Core> cores;
    for (const auto& f : found) cores.push_back(f.second);
    return cores;
}

Cpu current_cpu() {
    Cpu cpu;
    GetCurrentProcessorNumberEx(&cpu);
    return cpu;
}

bool contains(const Core& core, const Cpu& cpu) {
    return cpu.Group == core.Group && ((core.Mask >> cpu.Number) & 1) != 0;
}

void pin(std::thread& thread, const Core& core) { SetThreadGroupAffinity(thread.native_handle(), &core, nullptr); }

#elif defined(__linux__)

using Core = cpu_set_t;
using Cpu = int;

// The cores this process may use, in the order of their first CPU: where cores differ, the fast ones usually come first.
std::vector<Core> physical_cores() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return {};
    std::vector<std::pair<int, Core>> found;  // with the core's first CPU, which names it
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        int first = cpu;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%d", &first) != 1) first = cpu;
            std::fclose(f);
        }
        auto core = std::find_if(found.begin(), found.end(), [&](const auto& c) { return c.first == first; });
        if (core == found.end()) {
            cpu_set_t none;
            CPU_ZERO(&none);
            core = found.emplace(found.end(), first, none);
        }
        CPU_SET(cpu, &core->second);
    }
    std::vector<Core> cores;
    for (const auto& f : found) cores.push_back(f.second);
    return cores;
}

Cpu current_cpu() { return sched_getcpu(); }
bool contains(const Core& core, Cpu cpu) { return cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &core); }
void pin(std::thread& thread, const Core& core) { pthread_setaffinity_np(thread.native_handle(), sizeof core, &core); }

#else

struct Core {};
struct Cpu {};
std::vector<Core> physical_cores() { return {}; }
Cpu current_cpu() { return {}; }
bool contains(const Core&, const Cpu&) { return false; }
void pin(std::thread&, const Core&) {}

#endif

// ---- Waiting

// One round of a spinning wait. Now and then it offers the CPU to other threads: with more threads than free cores, the
// one waited for may need it.
class Spin {
public:
    void wait() {
        cpu_pause();
        if (++rounds_ % 1024 == 0) std::this_thread::yield();
    }

private:
    unsigned rounds_ = 0;
};

// ---- Pieces

constexpr int kDim = 2048, kFfn = 512;
// Rows of a piece, about 2 us of work for one column: small, as at the end of a batch threads wait for the last one.
constexpr int kProductRows = 32, kDownRows = 128;
constexpr int kProductPieces = 2 * (kFfn / kProductRows), kDownPieces = kDim / kDownRows;  // per group

struct alignas(64) Column {
    const int8_t* xq;
    const float* xd;
    std::atomic<bool> ready;  // acts is
    ActBlock acts[kDim / 512];
};

struct alignas(64) JobScratch {
    float gate[kFfn], up[kFfn];
    int8_t q[kFfn];
    float d[kFfn / 32];
    ActBlock down_acts[kFfn / 512];
};

// Jobs with the same expert.
struct alignas(64) Group {
    int size;
    int jobs[kMaxGemvCols];
    int columns[kMaxGemvCols];  // of the jobs
    // Every thread writes these.
    alignas(64) std::atomic<int> products_left;  // gate and up pieces not finished
    std::atomic<int> to_activate;                // jobs whose activation nobody has begun; may fall below 0
    std::atomic<int> not_activated;              // jobs whose q, d and down_acts are not ready
};

// A hash table from pointers to small numbers.
class Numbers {
public:
    explicit Numbers(int capacity) : slots_(new int[size_for(capacity)]) {}
    // Empties the table and makes it ready for n numbers, at most `capacity`.
    void clear(int n) {
        size_ = size_for(n);
        std::fill(slots_.get(), slots_.get() + size_, kNone);
    }
    // The place of the number that was entered with this key and for which `same` holds, or of kNone if there is none.
    template <class Same>
    int& find(const void* key, Same same) {
        const uint64_t hash = (reinterpret_cast<uintptr_t>(key) * 0x9e3779b97f4a7c15ull) >> 32;
        for (size_t i = hash;; ++i) {
            int& slot = slots_[i & (size_ - 1)];
            if (slot == kNone || same(slot)) return slot;
        }
    }
    static constexpr int kNone = -1;

private:
    // A power of two that leaves at least half of the slots free.
    static size_t size_for(int n) {
        size_t size = 32;
        while (size < 2 * static_cast<size_t>(n)) size *= 2;
        return size;
    }
    std::unique_ptr<int[]> slots_;
    size_t size_ = 0;
};

// What a batch of up to `capacity` jobs needs.
struct Buffers {
    explicit Buffers(int n)
        : capacity(n),
          scratch(new JobScratch[n]),
          columns(new Column[n]),
          groups(new Group[n]),
          column_of(n),
          group_of(n) {}
    int capacity;
    std::unique_ptr<JobScratch[]> scratch;  // per job
    std::unique_ptr<Column[]> columns;
    std::unique_ptr<Group[]> groups;
    Numbers column_of, group_of;
};

}  // namespace

struct ExpertPool::Impl {
    explicit Impl(int threads);
    ~Impl();

    void begin();
    void end();
    void run(const ExpertJob* jobs, int n);
    int threads() const { return static_cast<int>(workers_.size()) + 1; }

private:
    enum class State { Parked, Spinning, Quit };
    static constexpr int kNobody = -1;

    void set_state(State state);
    void worker();
    size_t callers_core() const;
    void leave_callers_core();
    void prepare(const ExpertJob* jobs, int n);
    bool work_on_a_piece();
    void column_piece(int64_t piece);
    void product_piece(int64_t piece);
    void activate(Group& group);
    void down_piece(int64_t piece);

    const Isa isa_ = best_isa();

    // The batch. Written by run alone, while no piece is claimed.
    const ExpertJob* jobs_ = nullptr;
    int64_t column_pieces_ = 0, product_pieces_ = 0, pieces_ = 0;  // the last: of all kinds
    std::unique_ptr<Buffers> buffers_;

    // On cache lines of their own: every thread writes the first two all the time, and the workers poll state_.
    alignas(64) std::atomic<int64_t> unclaimed_{0};  // below 0 when several threads asked for the last piece
    alignas(64) std::atomic<int64_t> finished_{0};
    alignas(64) std::atomic<State> state_{State::Parked};  // changed only with mutex_ held

    alignas(64) std::mutex mutex_;
    std::condition_variable wake_;

    // Used by the caller's thread alone.
    std::vector<std::thread> workers_;
    const std::vector<Core> cores_ = physical_cores();
    std::vector<int> worker_on_;  // per core, its worker or kNobody
    size_t callers_core_;         // when last looked at; cores_.size() if unknown
};

ExpertPool::Impl::Impl(int threads) : worker_on_(cores_.size(), kNobody), callers_core_(callers_core()) {
    const int count = std::max(threads, 1) - 1;
    workers_.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        try {
            workers_.emplace_back([this] { worker(); });
        } catch (const std::exception&) {
            break;  // no more threads to be had
        }
    }
    // The caller's core comes last. Workers beyond the number of cores stay unpinned.
    const size_t n = cores_.size();
    const size_t skip = std::min(callers_core_, n);
    for (size_t i = 0; i < std::min(workers_.size(), n); ++i) {
        size_t core = i < skip ? i : i + 1;
        if (core >= n) core = skip < n ? skip : i;
        pin(workers_[i], cores_[core]);
        worker_on_[core] = static_cast<int>(i);
    }
}

ExpertPool::Impl::~Impl() {
    set_state(State::Quit);
    for (std::thread& t : workers_) t.join();
}

void ExpertPool::Impl::set_state(State state) {
    {
        // With the lock, a worker is either before its check of state_ and sees the new one, or already waiting and gets
        // the notification.
        const std::lock_guard<std::mutex> lock(mutex_);
        state_.store(state, std::memory_order_relaxed);
    }
    if (state != State::Parked) wake_.notify_all();
}

void ExpertPool::Impl::begin() {
    leave_callers_core();
    if (state_.load(std::memory_order_relaxed) != State::Spinning) set_state(State::Spinning);
}

void ExpertPool::Impl::end() {
    if (state_.load(std::memory_order_relaxed) != State::Parked) set_state(State::Parked);
}

void ExpertPool::Impl::worker() {
    set_default_float_env();
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return state_.load(std::memory_order_relaxed) != State::Parked; });
            if (state_.load(std::memory_order_relaxed) == State::Quit) return;
        }
        Spin spin;
        while (state_.load(std::memory_order_relaxed) == State::Spinning) {
            if (work_on_a_piece()) {
                spin = Spin();
            } else {
                spin.wait();
            }
        }
    }
}

size_t ExpertPool::Impl::callers_core() const {
    const Cpu cpu = current_cpu();
    size_t core = 0;
    while (core < cores_.size() && !contains(cores_[core], cpu)) ++core;
    return core;
}

// The caller is not pinned, and the OS may move it to the core of a worker that spins there. Both would then run at half
// speed until one of them sleeps, so the worker goes to a free core if there is one.
void ExpertPool::Impl::leave_callers_core() {
    if (workers_.empty()) return;
    if (callers_core_ < cores_.size() && contains(cores_[callers_core_], current_cpu())) return;
    callers_core_ = callers_core();
    if (callers_core_ == cores_.size() || worker_on_[callers_core_] == kNobody) return;
    for (size_t core = 0; core < cores_.size(); ++core) {
        if (worker_on_[core] != kNobody) continue;
        std::swap(worker_on_[core], worker_on_[callers_core_]);
        pin(workers_[static_cast<size_t>(worker_on_[core])], cores_[core]);
        return;
    }
}

void ExpertPool::Impl::run(const ExpertJob* jobs, int n) {
    if (n <= 0) return;
    prepare(jobs, n);
    const bool asleep = state_.load(std::memory_order_relaxed) == State::Parked;
    if (asleep) {
        begin();
    } else {
        leave_callers_core();
    }
    unclaimed_.store(pieces_, std::memory_order_release);
    while (work_on_a_piece()) {
    }
    Spin spin;
    // Acquire, so that the outputs are visible to the caller.
    while (finished_.load(std::memory_order_acquire) != pieces_) spin.wait();
    if (asleep) end();
}

void ExpertPool::Impl::prepare(const ExpertJob* jobs, int n) {
    if (!buffers_ || n > buffers_->capacity) buffers_.reset(new Buffers(std::max(n, 16)));
    Buffers& buf = *buffers_;
    buf.column_of.clear(n);
    buf.group_of.clear(n);
    int columns = 0, groups = 0;
    for (int i = 0; i < n; ++i) {
        const ExpertJob& job = jobs[i];
        int& column = buf.column_of.find(
            job.xq, [&](int c) { return buf.columns[c].xq == job.xq && buf.columns[c].xd == job.xd; });
        if (column == Numbers::kNone) {
            column = columns++;
            Column& c = buf.columns[column];
            c.xq = job.xq;
            c.xd = job.xd;
            c.ready.store(false, std::memory_order_relaxed);
        }
        // The last group of the job's expert.
        int& group = buf.group_of.find(job.w[0], [&](int g) {
            const ExpertJob& other = jobs[buf.groups[g].jobs[0]];
            return std::equal(job.w, job.w + 3, other.w) && std::equal(job.code, job.code + 3, other.code);
        });
        if (group == Numbers::kNone || buf.groups[group].size == kMaxGemvCols) {
            group = groups++;
            buf.groups[group].size = 0;
        }
        Group& g = buf.groups[group];
        g.jobs[g.size] = i;
        g.columns[g.size++] = column;
    }
    for (int i = 0; i < groups; ++i) {
        Group& g = buf.groups[i];
        g.products_left.store(kProductPieces, std::memory_order_relaxed);
        g.to_activate.store(g.size, std::memory_order_relaxed);
        g.not_activated.store(g.size, std::memory_order_relaxed);
    }
    jobs_ = jobs;
    column_pieces_ = columns;
    product_pieces_ = int64_t{groups} * kProductPieces;
    pieces_ = column_pieces_ + product_pieces_ + int64_t{groups} * kDownPieces;
    finished_.store(0, std::memory_order_relaxed);
}

// Claims a piece and computes it; false if there is none.
bool ExpertPool::Impl::work_on_a_piece() {
    // Look first: counting down where nothing is left would take the cache line from everyone all the time.
    if (unclaimed_.load(std::memory_order_relaxed) <= 0) return false;
    const int64_t left = unclaimed_.fetch_sub(1, std::memory_order_acquire);
    if (left <= 0) return false;
    const int64_t piece = pieces_ - left;
    if (piece < column_pieces_) {
        column_piece(piece);
    } else if (piece < column_pieces_ + product_pieces_) {
        product_piece(piece - column_pieces_);
    } else {
        down_piece(piece - column_pieces_ - product_pieces_);
    }
    // The last access: with all pieces finished, run returns and the batch is gone.
    finished_.fetch_add(1, std::memory_order_release);
    return true;
}

void ExpertPool::Impl::column_piece(int64_t piece) {
    Column& c = buffers_->columns[piece];
    prepare_acts(c.xq, c.xd, kDim, c.acts);
    c.ready.store(true, std::memory_order_release);
}

void ExpertPool::Impl::product_piece(int64_t piece) {
    Group& group = buffers_->groups[piece / kProductPieces];
    const int at = static_cast<int>(piece % kProductPieces);
    const int matrix = at / (kProductPieces / 2);  // gate, then up
    const int row = at % (kProductPieces / 2) * kProductRows;
    const ActBlock* acts[kMaxGemvCols];
    const int8_t* xq[kMaxGemvCols];
    const float* xd[kMaxGemvCols];
    float* y[kMaxGemvCols];
    Spin spin;
    for (int i = 0; i < group.size; ++i) {
        const Column& c = buffers_->columns[group.columns[i]];
        while (!c.ready.load(std::memory_order_acquire)) spin.wait();
        JobScratch& s = buffers_->scratch[group.jobs[i]];
        acts[i] = c.acts;
        xq[i] = c.xq;
        xd[i] = c.xd;
        y[i] = matrix == 0 ? s.gate : s.up;
    }
    const ExpertJob& job = jobs_[group.jobs[0]];
    gemv_cols(isa_, job.code[matrix], job.w[matrix], acts, xq, xd, y, group.size, row, row + kProductRows, kDim);
    // Release what this piece wrote; acquire, in the last one, what the others did.
    if (group.products_left.fetch_sub(1, std::memory_order_acq_rel) == 1) activate(group);
}

// Computes activations until all of the group's have been begun. Its products must be finished.
void ExpertPool::Impl::activate(Group& group) {
    while (group.to_activate.load(std::memory_order_relaxed) > 0) {
        const int left = group.to_activate.fetch_sub(1, std::memory_order_relaxed);
        if (left <= 0) return;
        JobScratch& s = buffers_->scratch[group.jobs[group.size - left]];
        expert_swiglu_quant(isa_, s.gate, s.up, s.q, s.d, kFfn);
        prepare_acts(s.q, s.d, kFfn, s.down_acts);
        group.not_activated.fetch_sub(1, std::memory_order_release);
    }
}

void ExpertPool::Impl::down_piece(int64_t piece) {
    Group& group = buffers_->groups[piece / kDownPieces];
    Spin spin;
    while (group.products_left.load(std::memory_order_acquire) != 0) spin.wait();
    activate(group);
    while (group.not_activated.load(std::memory_order_acquire) != 0) spin.wait();
    const ActBlock* acts[kMaxGemvCols];
    const int8_t* xq[kMaxGemvCols];
    const float* xd[kMaxGemvCols];
    float* y[kMaxGemvCols];
    for (int i = 0; i < group.size; ++i) {
        const JobScratch& s = buffers_->scratch[group.jobs[i]];
        acts[i] = s.down_acts;
        xq[i] = s.q;
        xd[i] = s.d;
        y[i] = jobs_[group.jobs[i]].out;
    }
    const ExpertJob& job = jobs_[group.jobs[0]];
    const int row = static_cast<int>(piece % kDownPieces) * kDownRows;
    gemv_cols(isa_, job.code[2], job.w[2], acts, xq, xd, y, group.size, row, row + kDownRows, kFfn);
}

// A new thread starts so on Windows, but on Linux with the settings of its creator.
void set_default_float_env() {
    std::fesetenv(FE_DFL_ENV);
    // The flush-to-zero bits are no part of the C standard's environment: older C libraries leave them as they are.
#if defined(_M_X64) || defined(__x86_64__)
    _mm_setcsr(0x1F80);
#elif defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ volatile("msr fpcr, %0" : : "r"(uint64_t{0}));
#endif
}

void cpu_pause() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#elif defined(_MSC_VER)
    __yield();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

int physical_core_count() {
    const size_t cores = physical_cores().size();
    return static_cast<int>(cores > 0 ? cores : std::max(1u, std::thread::hardware_concurrency()));
}

int logical_core_count() {
    return std::max(physical_core_count(), static_cast<int>(std::thread::hardware_concurrency()));
}

ExpertPool::ExpertPool(int threads) : impl_(new Impl(threads)) {}
ExpertPool::~ExpertPool() = default;
void ExpertPool::begin() { impl_->begin(); }
void ExpertPool::end() { impl_->end(); }
void ExpertPool::run(const ExpertJob* jobs, int n) { impl_->run(jobs, n); }
int ExpertPool::threads() const { return impl_->threads(); }

}  // namespace hyperburn::cpu

struct hyperburn_cpu_pool {
    explicit hyperburn_cpu_pool(int threads) : pool(threads) {}
    hyperburn::cpu::ExpertPool pool;
};

extern "C" hyperburn_status hyperburn_cpu_pool_create(int32_t threads, hyperburn_cpu_pool** out) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!out) return hyperburn_fail(HYPERBURN_ERR_INVALID, "null argument");
        *out = nullptr;
        if (threads < 1 || threads > 1024) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%d threads", threads);
        *out = new hyperburn_cpu_pool(threads);
        return HYPERBURN_OK;
    });
}

extern "C" void hyperburn_cpu_pool_destroy(hyperburn_cpu_pool* pool) { delete pool; }

extern "C" int32_t hyperburn_cpu_pool_threads(const hyperburn_cpu_pool* pool) { return pool ? pool->pool.threads() : 0; }

extern "C" hyperburn_status hyperburn_cpu_pool_begin(hyperburn_cpu_pool* pool) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!pool) return hyperburn_fail(HYPERBURN_ERR_INVALID, "null argument");
        pool->pool.begin();
        return HYPERBURN_OK;
    });
}

extern "C" hyperburn_status hyperburn_cpu_pool_end(hyperburn_cpu_pool* pool) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!pool) return hyperburn_fail(HYPERBURN_ERR_INVALID, "null argument");
        pool->pool.end();
        return HYPERBURN_OK;
    });
}

extern "C" hyperburn_status hyperburn_cpu_pool_run(hyperburn_cpu_pool* pool, const hyperburn_cpu_expert_job* jobs, int32_t n) {
    using namespace hyperburn::cpu;
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!pool || (n > 0 && !jobs)) return hyperburn_fail(HYPERBURN_ERR_INVALID, "null argument");
        if (n < 0) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%d jobs", n);
        std::vector<ExpertJob> batch;
        batch.reserve(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            const hyperburn_cpu_expert_job& j = jobs[i];
            if (!j.w[0] || !j.w[1] || !j.w[2] || !j.xq || !j.xd || !j.out) {
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "job %d has a null pointer", i);
            }
            for (const int32_t code : j.code) {
                if (!is_expert_format(code)) return hyperburn_fail(HYPERBURN_ERR_INVALID, "weight format code %d", code);
            }
            batch.push_back({{j.w[0], j.w[1], j.w[2]}, {j.code[0], j.code[1], j.code[2]}, j.xq, j.xd, j.out});
        }
        pool->pool.run(batch.data(), n);
        return HYPERBURN_OK;
    });
}
