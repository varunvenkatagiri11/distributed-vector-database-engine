#include "vecdb/hnsw_index.h"

#include <algorithm>
#include <stdexcept>

#include "vecdb/distance.h"

namespace vecdb {

HnswIndex::HnswIndex(HnswParams params) : params_(params) {}

void HnswIndex::insert(VectorId id, const Vector& v) {
    if (v.size() != params_.dim) throw std::invalid_argument("dimension mismatch");
    // Reject zero vectors up front so cosine searches can never hit one.
    if (params_.metric == Metric::Cosine && norm(v) == 0.f)
        throw std::invalid_argument("zero vector not allowed with cosine metric");
    std::unique_lock lock(mu_);
    vectors_[id] = v;
}

bool HnswIndex::remove(VectorId id) {
    std::unique_lock lock(mu_);
    return vectors_.erase(id) > 0;
}

std::vector<SearchResult> HnswIndex::search(const Vector& query, std::size_t k) const {
    if (query.size() != params_.dim) throw std::invalid_argument("dimension mismatch");
    std::shared_lock lock(mu_);
    std::vector<SearchResult> results;
    results.reserve(vectors_.size());
    for (const auto& [id, v] : vectors_)
        results.push_back({id, distance(params_.metric, query, v)});
    const std::size_t n = std::min(k, results.size());
    std::partial_sort(results.begin(), results.begin() + n, results.end(),
                      [](const auto& a, const auto& b) { return a.distance < b.distance; });
    results.resize(n);
    return results;
}

std::size_t HnswIndex::size() const {
    std::shared_lock lock(mu_);
    return vectors_.size();
}

}  // namespace vecdb
