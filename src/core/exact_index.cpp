#include "vecdb/exact_index.h"

#include <algorithm>
#include <cmath>
#include <queue>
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

// RanksBefore: THE ranking rule for search results, used everywhere a result
// order is decided (heap admission, heap layout, final output).
//
//   a ranks before b  <=>  a.distance < b.distance
//                          or (a.distance == b.distance and a.id < b.id)
//
// i.e. smaller distance wins; on an exact distance tie, the SMALLER ID wins.
//
// Why a tie-break at all: without it, vectors at the same distance would come
// back in whatever order the scan visited them, so an unrelated insert could
// change a query's answer. With it, the result is a pure function of the data.
//
// Because IDs are unique within an index, no two candidates are ever
// "equal" under this rule: it is a strict TOTAL order. That is what makes the
// top-k set well defined even with ties, and the heap's result identical to
// a full sort's.
//
// It is a valid strict ordering only because distances are never NaN: inputs
// are checked to be finite, and the distance functions accumulate in double,
// so overflow can at worst produce +/-inf, which compares normally.
//
// It is a struct (a "function object") rather than a plain function so it
// can be named as a template argument of std::priority_queue below.
struct RanksBefore {
    bool operator()(const SearchResult& a, const SearchResult& b) const noexcept {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.id < b.id;
    }
};

// A bounded MAX heap of candidates.
//
// std::priority_queue keeps the element that is "largest" under its
// comparator at top(). With RanksBefore as the comparator, "largest" means
// "ranks last", so top() is always the WORST of the candidates kept so far:
// the one with the largest distance (or, on a tie, the largest ID). That is
// exactly the element to compare against, and to evict, when a better
// candidate shows up.
using CandidateHeap =
    std::priority_queue<SearchResult, std::vector<SearchResult>, RanksBefore>;

}  // namespace

ExactIndex::ExactIndex(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
    if (dim_ == 0) {
        throw std::invalid_argument("ExactIndex: dimension must be greater than 0");
    }
}

void ExactIndex::validate(const Vector& v, const char* what) const {
    if (v.size() != dim_) {
        throw std::invalid_argument(std::string("ExactIndex::") + what +
                                    ": expected dimension " + std::to_string(dim_) +
                                    ", got " + std::to_string(v.size()));
    }

    // NaN poisons every comparison (NaN < x and NaN > x are both false), so a
    // single NaN would silently corrupt search ordering; infinities overflow
    // distance sums to inf or NaN. Reject both at the door.
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            throw std::invalid_argument(std::string("ExactIndex::") + what +
                                        ": non-finite value at component " +
                                        std::to_string(i));
        }
    }

    // Cosine distance divides by the vector's length. Catching zero vectors
    // here means search() can never fail halfway through the scan.
    if (metric_ == Metric::Cosine && norm(v) == 0.f) {
        throw std::invalid_argument(std::string("ExactIndex::") + what +
                                    ": zero vector has no direction under cosine metric");
    }
}

void ExactIndex::insert(VectorId id, const Vector& v) {
    // ---- 1. Validate everything before touching any state. ----------------
    // Checking first means a rejected insert can never leave the index
    // half-modified.
    validate(v, "insert");
    if (id_to_row_.contains(id)) {
        throw std::invalid_argument("ExactIndex::insert: duplicate id " +
                                    std::to_string(id));
    }

    // ---- 2. Do every step that can fail (allocate) before committing. ------
    // reserve_for may throw std::bad_alloc, but reserving capacity does not
    // change size() or any stored value, so the index is still logically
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
}

std::vector<SearchResult> ExactIndex::search(const Vector& query, std::size_t k) const {
    // ---- 1. Validate the query. ----------------------------------------------
    // Same rules as insert(): every distance computed below is then
    // guaranteed to be well-defined (no dimension mismatch, no NaN).
    validate(query, "search");

    // ---- 2. Edge cases. --------------------------------------------------------
    // k == 0 or an empty index: nothing to return.
    // k >= n: every vector is in the answer; capping k means the heap never
    // reserves more than n slots and the loop below needs no special case.
    const std::size_t n = size();
    if (k == 0 || n == 0) return {};
    k = std::min(k, n);

    // ---- 3. Scan every vector, keeping only the best k in a max heap. -------
    // Cost: n distance computations, O(n * dim), same as before. This is the
    //       "exact" part: no vector is skipped, so the true top k is found.
    //       Each heap push/pop is O(log k), so selection is O(n log k)
    //       instead of O(n log n) for sorting every candidate.
    // Memory: the heap never holds more than k entries, so extra memory is
    //       O(k) instead of the O(n) array of every candidate we used before.
    //
    // The heap's storage is reserved up front so it never reallocates.
    std::vector<SearchResult> storage;
    storage.reserve(k);
    CandidateHeap heap(RanksBefore{}, std::move(storage));
    const RanksBefore ranks_before;

    // Rows are visited in storage order, walking the contiguous buffer front
    // to back (cache-friendly).
    for (std::size_t row = 0; row < n; ++row) {
        const SearchResult candidate{ids_[row], distance(metric_, query, row_view(row))};

        if (heap.size() < k) {
            // Fewer than k kept so far: every candidate is provisionally in.
            heap.push(candidate);
        } else if (ranks_before(candidate, heap.top())) {
            // Heap is full and the candidate beats the current worst: the
            // worst can no longer be in the final top k, so evict it.
            //
            // Using the same RanksBefore rule here as for the heap's ordering
            // is what keeps tie-breaking consistent: a candidate at the SAME
            // distance as the worst but with a SMALLER ID replaces it, exactly
            // as a full sort would place it ahead.
            heap.pop();
            heap.push(candidate);
        }
        // Otherwise the candidate ranks after all k kept entries, so it can
        // never make the final answer: drop it.
    }

    // ---- 4. Extract results best-first. ----------------------------------------
    // Popping a max heap yields the WORST remaining entry each time, so we
    // fill the output from the back to the front. The result is sorted
    // best -> worst under RanksBefore (ascending distance, then ascending ID)
    // without a separate sort: k pops at O(log k) each = O(k log k).
    std::vector<SearchResult> results(heap.size());
    for (std::size_t i = results.size(); i-- > 0;) {
        results[i] = heap.top();
        heap.pop();
    }
    return results;
}

std::vector<SearchResult> ExactIndex::search_full_sort(const Vector& query,
                                                       std::size_t k) const {
    // Same validation and edge cases as search(), so the two are
    // interchangeable in benchmarks and tests.
    validate(query, "search_full_sort");
    const std::size_t n = size();
    if (k == 0 || n == 0) return {};
    k = std::min(k, n);

    // Score every vector into one array: O(n) extra memory.
    std::vector<SearchResult> candidates;
    candidates.reserve(n);
    for (std::size_t row = 0; row < n; ++row) {
        candidates.push_back({ids_[row], distance(metric_, query, row_view(row))});
    }

    // Sort ALL n candidates, O(n log n), even though only k are returned.
    // Same RanksBefore rule as the heap, so the output is identical.
    std::sort(candidates.begin(), candidates.end(), RanksBefore{});
    candidates.resize(k);
    return candidates;
}

std::span<const float> ExactIndex::get(VectorId id) const {
    const auto it = id_to_row_.find(id);
    if (it == id_to_row_.end()) {
        throw std::out_of_range("ExactIndex::get: unknown id " + std::to_string(id));
    }
    return row_view(it->second);
}

}  // namespace vecdb
