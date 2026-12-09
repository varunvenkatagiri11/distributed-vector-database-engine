#pragma once

#include <cstdint>
#include <vector>

namespace vecdb {

using VectorId = std::uint64_t;
using Vector = std::vector<float>;

struct SearchResult {
    VectorId id;
    float distance;
};

enum class Metric { L2, InnerProduct, Cosine };

}  // namespace vecdb
