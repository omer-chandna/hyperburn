// Internal: thread-local error message behind hyperburn_last_error().
#ifndef HYPERBURN_CORE_ERROR_H
#define HYPERBURN_CORE_ERROR_H

#include <exception>
#include <new>

#include "hyperburn/engine.h"

// Records a printf-style message for this thread and returns `status`.
hyperburn_status hyperburn_fail(hyperburn_status status, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

// Runs `fn` (returning hyperburn_status), mapping C++ exceptions to status codes.
template <class F>
hyperburn_status hyperburn_guard(F &&fn) {
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        return hyperburn_fail(HYPERBURN_ERR_OOM, "out of host memory");
    } catch (const std::exception &e) {
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s", e.what());
    } catch (...) {
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "unknown native error");
    }
}

#endif
