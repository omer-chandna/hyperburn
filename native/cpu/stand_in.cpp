// The stand-in of stand_in.h, and its C entry points of hyperburn/cpu.h.
//
// `turn_` is the turn. `trips_` counts the owner's comings and goings: odd while it is away. The thread looks at it
// every `patience` and steps in when the owner is away on the same trip as at the last look. It checks that again with
// the turn in hand: the owner ends a trip only after it has taken the turn back.
//
// On Windows the default timer ticks every 15.6 ms, so std::condition_variable::wait_for(1 ms) sleeps 16 to 31 ms.
// A high-resolution waitable timer (Windows 10 1803+) wakes at the requested millisecond without altering the system
// clock for other processes.

#include "cpu/stand_in.h"

#include <algorithm>
#include <atomic>
#if !defined(_WIN32)
#include <condition_variable>
#endif
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

#include "core/error.h"
#include "hyperburn/cpu.h"

namespace hyperburn::cpu {

struct StandIn::Impl {
    void watch();
    void signal_wake();

    std::chrono::milliseconds patience;
    std::function<void()> work;

    std::mutex turn_;
    std::atomic<uint64_t> trips_{0};
    std::atomic<bool> wanted_{false};

#if defined(_WIN32)
    HANDLE timer_ = nullptr;
    HANDLE wake_ev_ = nullptr;
    std::atomic<bool> on_{false};
    std::atomic<bool> asleep_{false};
    std::atomic<bool> quit_{false};
#else
    std::mutex mutex_;  // of what follows
    std::condition_variable wake_;
    bool on_ = false;      // between begin and end
    bool asleep_ = false;  // until the next begin
    bool quit_ = false;
#endif
    std::thread thread_;
};

#if defined(_WIN32)
void StandIn::Impl::signal_wake() {
    if (wake_ev_) SetEvent(wake_ev_);
}

void StandIn::Impl::watch() {
    uint64_t last = 0;
    const int64_t ms =
        std::clamp<int64_t>(patience.count(), 1, static_cast<int64_t>(INFINITE) - 1);
    const LONGLONG due_100ns = -static_cast<LONGLONG>(ms) * 10000LL;
    HANDLE handles[2] = {wake_ev_, timer_};
    for (;;) {
        if (quit_.load(std::memory_order_seq_cst)) return;
        if (on_.load(std::memory_order_seq_cst)) {
            if (timer_) {
                LARGE_INTEGER li;
                li.QuadPart = due_100ns;
                SetWaitableTimer(timer_, &li, 0, nullptr, nullptr, FALSE);
                const DWORD r = WaitForMultipleObjects(2, handles, FALSE, INFINITE);
                if (r == WAIT_FAILED) return;
                if (r != WAIT_OBJECT_0 + 1) continue;
            } else {
                const DWORD r = WaitForSingleObject(wake_ev_, static_cast<DWORD>(ms));
                if (r == WAIT_FAILED) return;
                if (r != WAIT_TIMEOUT) continue;
            }
        } else {
            asleep_.store(true, std::memory_order_seq_cst);
            if (!on_.load(std::memory_order_seq_cst) && !quit_.load(std::memory_order_seq_cst)) {
                WaitForSingleObject(wake_ev_, INFINITE);
            }
            asleep_.store(false, std::memory_order_seq_cst);
            last = 0;
        }
        if (quit_.load(std::memory_order_seq_cst)) return;
        const uint64_t trip = trips_.load(std::memory_order_relaxed);
        if (trip != std::exchange(last, trip) || trip % 2 == 0) continue;
        const std::unique_lock<std::mutex> turn(turn_, std::try_to_lock);
        if (turn && trips_.load(std::memory_order_relaxed) == trip) work();
    }
}
#else
void StandIn::Impl::signal_wake() { wake_.notify_all(); }

void StandIn::Impl::watch() {
    uint64_t last = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (on_) {
                wake_.wait_for(lock, patience, [this] { return quit_; });
            } else {
                asleep_ = true;
                wake_.wait(lock, [this] { return on_ || quit_; });
                asleep_ = false;
            }
            if (quit_) return;
        }
        const uint64_t trip = trips_.load(std::memory_order_relaxed);
        if (trip != std::exchange(last, trip) || trip % 2 == 0) continue;
        const std::unique_lock<std::mutex> turn(turn_, std::try_to_lock);
        if (turn && trips_.load(std::memory_order_relaxed) == trip) work();
    }
}
#endif

StandIn::StandIn(std::chrono::milliseconds patience, std::function<void()> work) : impl_(new Impl) {
    impl_->patience = patience;
    impl_->work = std::move(work);
#if defined(_WIN32)
    impl_->wake_ev_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    impl_->timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    if (!impl_->timer_) impl_->timer_ = CreateWaitableTimerW(nullptr, FALSE, nullptr);
    if (!impl_->wake_ev_) return;
#endif
    try {
        impl_->thread_ = std::thread([impl = impl_.get()] { impl->watch(); });
    } catch (const std::exception&) {
        // No more threads to be had.
    }
}

StandIn::~StandIn() {
#if defined(_WIN32)
    impl_->quit_.store(true, std::memory_order_seq_cst);
    impl_->signal_wake();
    if (impl_->thread_.joinable()) impl_->thread_.join();
    if (impl_->timer_) CloseHandle(impl_->timer_);
    if (impl_->wake_ev_) CloseHandle(impl_->wake_ev_);
#else
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex_);
        impl_->quit_ = true;
    }
    impl_->signal_wake();
    if (impl_->thread_.joinable()) impl_->thread_.join();
#endif
}

void StandIn::begin() {
    impl_->turn_.lock();
#if defined(_WIN32)
    impl_->on_.store(true, std::memory_order_seq_cst);
    if (impl_->asleep_.load(std::memory_order_seq_cst)) impl_->signal_wake();
#else
    bool asleep = false;
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex_);
        impl_->on_ = true;
        asleep = impl_->asleep_;
    }
    if (asleep) impl_->signal_wake();
#endif
}

void StandIn::end() {
#if defined(_WIN32)
    impl_->on_.store(false, std::memory_order_seq_cst);
#else
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex_);
        impl_->on_ = false;
    }
#endif
    impl_->turn_.unlock();
}

void StandIn::leave() {
    impl_->trips_.fetch_add(1, std::memory_order_relaxed);
    impl_->turn_.unlock();
}

void StandIn::come_back() {
    if (!impl_->turn_.try_lock()) {
        impl_->wanted_.store(true, std::memory_order_relaxed);
        impl_->turn_.lock();
        impl_->wanted_.store(false, std::memory_order_relaxed);
    }
    impl_->trips_.fetch_add(1, std::memory_order_relaxed);
}

bool StandIn::wanted() const { return impl_->wanted_.load(std::memory_order_relaxed); }

}  // namespace hyperburn::cpu

struct hyperburn_cpu_stand_in {
    hyperburn_cpu_stand_in(int32_t patience_ms, void (*work)(void*, const hyperburn_cpu_stand_in*), void* ctx)
        : stand_in(std::chrono::milliseconds(patience_ms), [work, ctx, this] { work(ctx, this); }) {}
    hyperburn::cpu::StandIn stand_in;
};

extern "C" hyperburn_status hyperburn_cpu_stand_in_create(int32_t patience_ms,
                                                      void (*work)(void* ctx, const hyperburn_cpu_stand_in* s), void* ctx,
                                                      hyperburn_cpu_stand_in** out) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!work || !out || patience_ms < 1) return hyperburn_fail(HYPERBURN_ERR_INVALID, "stand-in: bad argument");
        *out = new hyperburn_cpu_stand_in(patience_ms, work, ctx);
        return HYPERBURN_OK;
    });
}

extern "C" void hyperburn_cpu_stand_in_destroy(hyperburn_cpu_stand_in* s) { delete s; }
extern "C" void hyperburn_cpu_stand_in_begin(hyperburn_cpu_stand_in* s) { s->stand_in.begin(); }
extern "C" void hyperburn_cpu_stand_in_end(hyperburn_cpu_stand_in* s) { s->stand_in.end(); }
extern "C" void hyperburn_cpu_stand_in_leave(hyperburn_cpu_stand_in* s) { s->stand_in.leave(); }
extern "C" void hyperburn_cpu_stand_in_come_back(hyperburn_cpu_stand_in* s) { s->stand_in.come_back(); }
extern "C" int32_t hyperburn_cpu_stand_in_wanted(const hyperburn_cpu_stand_in* s) { return s->stand_in.wanted() ? 1 : 0; }
