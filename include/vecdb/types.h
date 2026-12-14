// =============================================================================
// types.h: the vocabulary types shared by the whole engine
// =============================================================================
//
// PURPOSE
//   Defines the handful of types every component uses to talk to every other
//   component: what a vector is, how a vector is identified, what a search
//   returns, and which distance metrics exist. It has no dependencies beyond
//   the standard library, so any header can include it cheaply.
//
// USED BY
//   Everything: distance functions, VectorStore, ExactIndex, HNSWIndex, the
//   write-ahead log, the node/coordinator servers, benchmarks and tests.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace vecdb {

// The caller's identifier for a vector (e.g. a document or product ID).
// Any 64-bit value is allowed; IDs need not be dense, ordered or small.
// Indexes translate it to their own dense internal numbering.
using VectorId = std::uint64_t;

// An owned vector (e.g. a caller's input or a query).
using Vector = std::vector<float>;

// A non-owning, read-only view of `dim` contiguous floats. Used to look at a
// vector stored inside an index's buffer without copying it. A Vector
// converts to a VectorView implicitly.
using VectorView = std::span<const float>;

// One hit returned by a k-nearest-neighbor search: which vector, and how far
// it is from the query. Every index returns these ranked closest first, with
// equal distances ordered by ascending id.
struct SearchResult {
    VectorId id;
    float distance;  // smaller = more similar, for every metric

    // Member-wise equality, so tests can compare whole result lists.
    bool operator==(const SearchResult&) const = default;
};

// How "closeness" between two vectors is measured. Each metric is turned into
// a distance where SMALLER means MORE SIMILAR, so ranking code never needs to
// know which metric is in use (see distance.h for the formulas).
enum class Metric {
    L2,            // squared Euclidean distance: straight-line closeness
    InnerProduct,  // negated dot product: larger dot product = closer.
                   // NOT a true distance (a vector is not closest to itself),
                   // so HNSW cannot guarantee every vector stays reachable:
                   // short vectors inside the data's outer shell may be cut
                   // off (they can never be a top-1 result anyway). Prefer
                   // Cosine on normalized vectors, which ranks identically.
    Cosine,        // 1 - cos(angle): direction only, length ignored
};

}  // namespace vecdb
