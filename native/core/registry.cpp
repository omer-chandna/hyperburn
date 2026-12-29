#include "hyperburn/engine.h"

const hyperburn_engine_desc &hyperburn_toy_engine_desc();         // toy_engine.cpp
const hyperburn_engine_desc &hyperburn_toy_greedy_engine_desc();  // toy_engine.cpp

extern "C" const hyperburn_engine_desc *hyperburn_builtin_engines(int32_t *n) {
    static const hyperburn_engine_desc kEngines[] = {hyperburn_toy_engine_desc(), hyperburn_toy_greedy_engine_desc()};
    if (n != nullptr) *n = static_cast<int32_t>(sizeof kEngines / sizeof kEngines[0]);
    return kEngines;
}
