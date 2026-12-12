#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "vecdb/types.h"

namespace vecdb {

// ExactIndex stores vectors and answers exact (brute-force) k-nearest-neighbor
// queries.
// It is the correctness baseline the approximate HNSW index will be measured
// against, so it favors simplicity and predictable memory layout.
//
// Memory layout
// -------------
// All vectors live back to back in ONE contiguous std::vector<float>:
//
//   data_: [ v0[0] v0[1] ... v0[d-1] | v1[0] ... v1[d-1] | v2[0] ... ]
//            row 0                     row 1               row 2
//
// Vector i ("row i") starts at data_[i * dim_]. Compared with storing a
// std::vector<float> per vector, this:
//   * makes a full scan read memory sequentially, which the CPU cache and
//     hardware prefetcher handle far better than chasing scattered pointers;
//   * avoids one heap allocation (plus bookkeeping overhead) per vector;
//   * makes it trivial to hand the whole block to SIMD code or write it to disk.
//
// IDs
// ---
// Callers identify vectors by a 64-bit VectorId of their choosing, which need
// not be dense or ordered. Two structures translate between IDs and rows:
//   * ids_[row]          -> the VectorId stored in that row (row -> ID)
//   * id_to_row_[id]     -> the row holding that ID         (ID -> row, O(1) avg)
// Invariant: ids_.size() == id_to_row_.size() == data_.size() / dim_.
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
    std::size_t size() const noexcept { return ids_.size(); }

    // Dimension every stored vector has.
    std::size_t dim() const noexcept { return dim_; }

    // Distance function used by search().
    Metric metric() const noexcept { return metric_; }

    // True if a vector with this ID is stored.
    bool contains(VectorId id) const { return id_to_row_.contains(id); }

    // Read-only view of the stored vector for `id`, pointing directly into the
    // contiguous buffer (no copy). Throws std::out_of_range if `id` is unknown.
    // The view is invalidated by the next insert(), which may reallocate.
    std::span<const float> get(VectorId id) const;

private:
    // Throws std::invalid_argument unless `v` is usable with this index:
    // correct dimension, all values finite, and non-zero under Cosine.
    // `what` names the caller in the error message ("insert" / "search").
    void validate(const Vector& v, const char* what) const;

    // Read-only view of row `row`; caller guarantees row < size().
    std::span<const float> row_view(std::size_t row) const noexcept {
        return {data_.data() + row * dim_, dim_};
    }

    std::size_t dim_;                                 // components per vector, fixed
    Metric metric_;                                   // how search() measures distance
    std::vector<float> data_;                         // size() * dim_ floats, row-major
    std::vector<VectorId> ids_;                       // row -> ID
    std::unordered_map<VectorId, std::size_t> id_to_row_;  // ID -> row
};

}  // namespace vecdb
