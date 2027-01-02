#pragma once

// Names a sequence prefix, so that a saved snapshot slot is not taken for the state after other tokens (slot_load in
// hyperburn/engine.h).

#include <cstddef>
#include <cstdint>

namespace hyperburn {

struct PrefixMark {
    uint64_t pos = 0;
    uint64_t hash = 0;  // FNV-1a over the tokens, four bytes at a time

    bool operator==(const PrefixMark &o) const { return pos == o.pos && hash == o.hash; }
};

inline PrefixMark prefix_mark(const int32_t *tokens, size_t n) {
    PrefixMark m{n, 14695981039346656037ull};
    for (size_t i = 0; i < n; ++i) m.hash = (m.hash ^ static_cast<uint32_t>(tokens[i])) * 1099511628211ull;
    return m;
}

}  // namespace hyperburn
