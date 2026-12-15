// =============================================================================
// vector_store.h: contiguous storage for an index's vectors
// =============================================================================
//
// PURPOSE
//   Owns the raw vectors of an index: stores them compactly, validates them,
//   maps caller IDs to dense row numbers, and measures distances between
//   stored vectors. It knows nothing about searching.
//
// HOW IT FITS
//   ExactIndex (brute force) and HNSWIndex (graph) are both built on a
//   VectorStore, so both accept exactly the same inputs and use exactly the
//   same memory layout and distance code. HNSW uses the row number directly
//   as its graph node ID.

#pragma once

#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>

#include "vecdb/types.h"

namespace vecdb {

// VectorStore owns the raw vectors for an index and nothing else: no search
// logic, no graph. Both ExactIndex (brute force) and HNSWIndex (graph) are
// built on top of it, so validation rules, memory layout and distance
// computation are identical in both and only written once.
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
// Rows and IDs
// ------------
// Callers identify vectors by a 64-bit VectorId of their choosing, which need
// not be dense or ordered. Internally every vector also has a ROW: its
// position in insertion order, 0, 1, 2, ... with no gaps. Rows are what
// indexes use internally (HNSW uses them as graph node numbers) because they
// are small, dense and index straight into arrays.
//   * ids_[row]       -> the VectorId stored in that row  (row -> ID)
//   * id_to_row_[id]  -> the row holding that ID          (ID -> row, O(1) avg)
// Invariant: ids_.size() == id_to_row_.size() == data_.size() / dim_.
//
// Rows never move: there is no delete yet, so a row number stays valid for
// the lifetime of the store.
//
// Thread safety
// -------------
// Not thread-safe; synchronization is added in a later step.
class VectorStore {
public:
    // Creates an empty store for vectors with exactly `dim` components,
    // compared with `metric`. Throws std::invalid_argument if dim == 0.
    VectorStore(std::size_t dim, Metric metric);

    // Throws std::invalid_argument unless `v` is usable with this store:
    //   * v.size() == dim()
    //   * every component is finite (no NaN, no +/-inf)
    //   * not all zeros when metric() is Cosine (a zero vector has no direction)
    // `context` (e.g. "ExactIndex::search") prefixes the error message.
    void validate(const Vector& v, const char* context) const;

    // Stores a copy of `v` under `id` and returns its row (== size() before
    // the call). Throws std::invalid_argument, leaving the store unchanged, if
    // validate() fails or `id` is already stored.
    //
    // Strong exception guarantee: if anything throws (including
    // std::bad_alloc), the store is exactly as it was before the call.
    std::size_t insert(VectorId id, const Vector& v, const char* context = "VectorStore::insert");

    // ---- Lookups -----------------------------------------------------------

    std::size_t size() const noexcept { return ids_.size(); }
    std::size_t dim() const noexcept { return dim_; }
    Metric metric() const noexcept { return metric_; }

    bool contains(VectorId id) const { return id_to_row_.contains(id); }

    // Row holding `id`, or std::nullopt if it is not stored.
    std::optional<std::size_t> row_of(VectorId id) const;

    // ID stored in `row`. Caller guarantees row < size().
    VectorId id_at(std::size_t row) const noexcept { return ids_[row]; }

    // Read-only view of the vector stored in `row` (row < size()), straight
    // into the buffer: no copy, no hash lookup. Invalidated by the next
    // insert (the buffer may move). Used to stream every vector to a snapshot.
    VectorView row(std::size_t row) const noexcept {
        return VectorView(data_.data() + row * dim_, dim_);
    }

    // Read-only view of the vector in `row`, pointing straight into the
    // contiguous buffer (no copy). Caller guarantees row < size(). The view
    // is invalidated by the next insert(), which may reallocate the buffer.
    VectorView view(std::size_t row) const noexcept {
        return {data_.data() + row * dim_, dim_};
    }

    // Read-only view of the vector stored under `id`.
    // Throws std::out_of_range if `id` is unknown.
    VectorView get(VectorId id) const;

    // ---- Distances (always under metric()) ----------------------------------
    // Smaller = more similar for every metric. Callers guarantee the rows
    // exist and the query has been validated.

    float distance(VectorView query, std::size_t row) const;
    float distance(std::size_t row_a, std::size_t row_b) const;

    // Pre-allocates room for `n` vectors in total, so inserting up to n
    // vectors causes no reallocation and leaves no spare capacity from
    // doubling. Purely a performance/memory hint: behavior is unchanged.
    void reserve(std::size_t n) {
        data_.reserve(n * dim_);
        ids_.reserve(n);
        id_to_row_.reserve(n);
    }

    // Allocated bytes of the float buffer (capacity, not just size).
    std::size_t vector_bytes() const noexcept { return data_.capacity() * sizeof(float); }

    // Approximate bytes of the ID bookkeeping: the row -> ID array plus an
    // estimate of the hash map (one pointer per bucket, plus one node per
    // entry holding the key/value pair and a next pointer).
    std::size_t id_bytes() const noexcept {
        constexpr std::size_t node_bytes =
            sizeof(std::pair<const VectorId, std::size_t>) + sizeof(void*);
        return ids_.capacity() * sizeof(VectorId) +
               id_to_row_.bucket_count() * sizeof(void*) + id_to_row_.size() * node_bytes;
    }

private:
    std::size_t dim_;                                       // components per vector, fixed
    Metric metric_;                                         // how distances are measured
    std::vector<float> data_;                               // size() * dim_ floats, row-major
    std::vector<VectorId> ids_;                             // row -> ID
    std::unordered_map<VectorId, std::size_t> id_to_row_;   // ID -> row
};

}  // namespace vecdb
