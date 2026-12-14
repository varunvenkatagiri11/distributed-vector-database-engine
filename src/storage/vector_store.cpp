// =============================================================================
// vector_store.cpp: implementation of VectorStore (see vector_store.h)
// =============================================================================
//
// PURPOSE
//   Input validation, the exception-safe insert, ID lookups and row-based
//   distance helpers for the shared vector storage.
//
// KEY IDEA: STRONG EXCEPTION GUARANTEE
//   insert() either fully succeeds or leaves the store exactly as it was,
//   even if memory runs out halfway. It does this by (1) validating
//   everything first, (2) doing every step that can fail (allocations)
//   before changing anything visible, and (3) committing with operations
//   that cannot fail.

#include "vecdb/vector_store.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "vecdb/distance.h"

namespace vecdb {

namespace {

// Makes sure `vec` can hold `needed` elements without reallocating.
//
// reserve(needed) alone would grow the buffer by exactly one vector on every
// insert, copying the whole buffer each time (O(n^2) total). Doubling the
// capacity instead keeps the amortized cost of an insert O(dim), the same
// growth policy push_back uses internally.
template <typename T>
void reserve_for(std::vector<T>& vec, std::size_t needed) {
    if (needed > vec.capacity()) {
        vec.reserve(std::max(needed, vec.capacity() * 2));
    }
}

}  // namespace

VectorStore::VectorStore(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
    if (dim_ == 0) {
        throw std::invalid_argument("VectorStore: dimension must be greater than 0");
    }
}

void VectorStore::validate(const Vector& v, const char* context) const {
    if (v.size() != dim_) {
        throw std::invalid_argument(std::string(context) + ": expected dimension " +
                                    std::to_string(dim_) + ", got " +
                                    std::to_string(v.size()));
    }

    // NaN poisons every comparison (NaN < x and NaN > x are both false), so a
    // single NaN would silently corrupt search ordering; infinities overflow
    // distance sums to inf or NaN. Reject both at the door.
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            throw std::invalid_argument(std::string(context) +
                                        ": non-finite value at component " +
                                        std::to_string(i));
        }
    }

    // Cosine distance divides by the vector's length. Catching zero vectors
    // here means a search can never fail halfway through.
    if (metric_ == Metric::Cosine && norm(v) == 0.f) {
        throw std::invalid_argument(std::string(context) +
                                    ": zero vector has no direction under cosine metric");
    }
}

std::size_t VectorStore::insert(VectorId id, const Vector& v, const char* context) {
    // ---- 1. Validate everything before touching any state. ----------------
    // Checking first means a rejected insert can never leave the store
    // half-modified.
    validate(v, context);
    if (id_to_row_.contains(id)) {
        throw std::invalid_argument(std::string(context) + ": duplicate id " +
                                    std::to_string(id));
    }

    // ---- 2. Do every step that can fail (allocate) before committing. ------
    // reserve_for may throw std::bad_alloc, but reserving capacity does not
    // change size() or any stored value, so the store is still logically
    // unchanged if it throws.
    reserve_for(data_, data_.size() + dim_);
    reserve_for(ids_, ids_.size() + 1);

    // The hash map insert may also throw (node allocation / rehash). The
    // standard guarantees a single-element emplace has no effect if it throws,
    // and nothing else has been modified yet.
    const std::size_t row = ids_.size();
    id_to_row_.emplace(id, row);

    // ---- 3. Commit. Nothing below can throw. --------------------------------
    // Capacity was reserved above, so these appends never reallocate, and
    // copying floats / uint64_t cannot throw.
    data_.insert(data_.end(), v.begin(), v.end());
    ids_.push_back(id);
    return row;
}

std::optional<std::size_t> VectorStore::row_of(VectorId id) const {
    const auto it = id_to_row_.find(id);
    if (it == id_to_row_.end()) return std::nullopt;
    return it->second;
}

VectorView VectorStore::get(VectorId id) const {
    const auto row = row_of(id);
    if (!row) throw std::out_of_range("VectorStore::get: unknown id " + std::to_string(id));
    return view(*row);
}

float VectorStore::distance(VectorView query, std::size_t row) const {
    return vecdb::distance(metric_, query, view(row));
}

float VectorStore::distance(std::size_t row_a, std::size_t row_b) const {
    return vecdb::distance(metric_, view(row_a), view(row_b));
}

}  // namespace vecdb
