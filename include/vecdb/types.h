#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace vecdb {

using VectorId = std::uint64_t;

// An owned vector (e.g. a caller's input or a query).
using Vector = std::vector<float>;

// A non-owning, read-only view of `dim` contiguous floats. Used to look at a
// vector stored inside an index's buffer without copying it. A Vector
// converts to a VectorView implicitly.
using VectorView = std::span<const float>;

struct SearchResult {
    VectorId id;
    float distance;  // smaller = more similar, for every metric

    bool operator==(const SearchResult&) const = default;
};

enum class Metric { L2, InnerProduct, Cosine };

}  // namespace vecdb
