// CUDA plugin entry points: the ABI version and the engines the plugin provides.
//
// The target is compiled with HYPERBURN_BUILDING_PLUGIN, so engine.h marks hyperburn_plugin_engines and
// hyperburn_last_error (core/error.cpp, linked into the plugin) for export.
#include <cstdint>

#include "hyperburn/engine.h"

#define HYPERBURN_PLUGIN_API extern "C" HYPERBURN_PLUGIN_EXPORT

const hyperburn_engine_desc& hyperburn_qwen35_cuda_desc();    // engines/qwen35/qwen35_cuda.cu
const hyperburn_engine_desc& hyperburn_qwen4exp_cuda_desc();  // engines/qwen4exp/qwen4exp_cuda.cu

namespace {

constexpr uint32_t kPluginAbiVersion = HYPERBURN_ABI_VERSION;

}  // namespace

HYPERBURN_PLUGIN_API uint32_t hyperburn_plugin_abi_version(void) { return kPluginAbiVersion; }

HYPERBURN_PLUGIN_API const hyperburn_engine_desc* hyperburn_plugin_engines(int32_t* n) {
  static const hyperburn_engine_desc engines[] = {
      hyperburn_qwen35_cuda_desc(),
      hyperburn_qwen4exp_cuda_desc(),
  };
  if (n != nullptr) *n = 2;
  return engines;
}
