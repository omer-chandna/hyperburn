#pragma once

// Error hook of the ported qwen-coder-kernel code. ak_set_error records the message behind the plugin's own
// hyperburn_last_error(), and the port's status codes are hyperburn_status values.

#include "../core/error.h"

using ak_status = hyperburn_status;
constexpr ak_status AK_OK = HYPERBURN_OK;
constexpr ak_status AK_ERR_CUDA = HYPERBURN_ERR_DEVICE;
constexpr ak_status AK_ERR_INVALID = HYPERBURN_ERR_INVALID;
constexpr ak_status AK_ERR_OOM = HYPERBURN_ERR_OOM;
constexpr ak_status AK_ERR_UNSUPPORTED = HYPERBURN_ERR_UNSUPPORTED;

inline void ak_set_error(const char* msg) { (void)hyperburn_fail(HYPERBURN_ERR_INVALID, "%s", msg); }
