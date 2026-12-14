// =============================================================================
// exact_index.h: exact (brute-force) k-nearest-neighbor index
// =============================================================================
//
// PURPOSE
//   The simplest correct vector index: compare the query with every stored
//   vector and return the k closest. It is too slow for large datasets
//   (O(n * dim) per query) but it is ALWAYS right, which makes it:
//     * the ground truth that HNSW's approximate results are checked against
//       (recall measurements in tests and the demo);
//     * the performance baseline HNSW is benchmarked against.
//
// HOW IT FITS
//   Storage and validation come from VectorStore; distances from distance.h.
//   This class only adds the search: a scan plus a bounded max-heap that
//   keeps the k best candidates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "vecdb/types.h"
#include "vecdb/vector_store.h"

namespace vecdb {

// ExactIndex stores vectors and answers exact (brute-force) k-nearest-neighbor
// queries. It is the correctness baseline the approximate HNSW index is
// measured against, so it favors simplicity and predictable behavior.
//
// Storage
// -------
// Vectors, IDs and validation live in a VectorStore (see vector_store.h):
// one contiguous float buffer plus an ID <-> row mapping. HNSWIndex uses the
// same VectorStore, so both indexes accept exactly the same inputs.
//
// Search
// ------
// search() compares the query with every stored vector and keeps the best k
// in a bounded max heap. Per query, with n vectors of dimension d:
//
//   distance computations    O(n * d)       every vector is scored
//   candidate selection      O(n log k)     heap of at most k entries
//   extra memory             O(k)           only the heap, not all n scores
//   accuracy                 exact          no vector is ever skipped
//
// O(n * d) per query is too slow for millions of vectors, but the answer is
// always exactly right, which makes this the reference for testing HNSW.
//
// Thread safety
// -------------
// Not thread-safe. Concurrent readers are fine only while no insert() runs;
// synchronization is added in a later step.
class ExactIndex {
public:
    // Creates an empty index for vectors with exactly `dim` components,
    // compared using `metric` (squared L2 by default).
    // Throws std::invalid_argument if dim == 0.
    explicit ExactIndex(std::size_t dim, Metric metric = Metric::L2);

    // Stores a copy of `v` under `id`.
    //
    // Throws std::invalid_argument, leaving the index unchanged, if:
    //   * v.size() != dim()             (wrong dimension)
    //   * an entry with `id` exists     (duplicate ID)
    //   * any component is NaN or +/-inf (non-finite value)
    //   * metric() is Cosine and v is all zeros (no direction to compare)
    //
    // Strong exception guarantee: if anything throws (including
    // std::bad_alloc), the index is exactly as it was before the call.
    void insert(VectorId id, const Vector& v);

    // Returns the k stored vectors closest to `query`, closest first.
    //
    // Ranking: ascending distance under metric(); vectors at exactly the same
    // distance are ordered by ascending ID (the smaller ID ranks first, and
    // wins the last slot when a tie straddles the k-th position). Results are
    // therefore deterministic and never depend on insertion order. The output
    // is identical to fully sorting every vector by (distance, id) and taking
    // the first k.
    //
    //   * k == 0          -> empty result
    //   * k >= size()     -> every stored vector, fully ranked
    //   * empty index     -> empty result
    //
    // Throws std::invalid_argument if the query has the wrong dimension,
    // contains NaN/inf, or is all zeros while metric() is Cosine.
    std::vector<SearchResult> search(const Vector& query, std::size_t k) const;

    // Same contract and identical output as search(), but implemented the
    // naive way: score all n vectors into an O(n) array, std::sort the whole
    // array, keep the first k. Selection costs O(n log n) time and O(n) extra
    // memory instead of O(n log k) and O(k).
    //
    // Kept as a baseline for benchmarks and as a cross-check in tests; use
    // search() in real code.
    std::vector<SearchResult> search_full_sort(const Vector& query, std::size_t k) const;

    // Number of vectors stored.
    std::size_t size() const noexcept { return store_.size(); }

    // Dimension every stored vector has.
    std::size_t dim() const noexcept { return store_.dim(); }

    // Distance function used by search().
    Metric metric() const noexcept { return store_.metric(); }

    // True if a vector with this ID is stored.
    bool contains(VectorId id) const { return store_.contains(id); }

    // Read-only view of the stored vector for `id`, pointing directly into the
    // contiguous buffer (no copy). Throws std::out_of_range if `id` is unknown.
    // The view is invalidated by the next insert(), which may reallocate.
    std::span<const float> get(VectorId id) const { return store_.get(id); }

private:
    VectorStore store_;  // vectors, IDs, validation and distances
};

}  // namespace vecdb
