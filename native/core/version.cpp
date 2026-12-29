#include "hyperburn/engine.h"

extern "C" {

uint32_t hyperburn_abi_version(void) { return HYPERBURN_ABI_VERSION; }

const char *hyperburn_native_version(void) { return HYPERBURN_VERSION_STRING; }

}
