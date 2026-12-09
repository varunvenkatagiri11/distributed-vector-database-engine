#pragma once

#include <cstddef>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "vecdb/types.h"

namespace vecdb {

struct HnswParams {
    std::size_t dim = 128;
    std::size_t M = 16;
    std::size_t ef_construction = 200;
    std::size_t ef_search = 64;
    Metric metric = Metric::L2;
};

// Placeholder index: brute-force search behind the HNSW interface.
// Replace internals with the hierarchical graph in src/hnsw/.
class HnswIndex {
public:
    explicit HnswIndex(HnswParams params);

    void insert(VectorId id, const Vector& v);
    bool remove(VectorId id);
    std::vector<SearchResult> search(const Vector& query, std::size_t k) const;
    std::size_t size() const;

private:
    HnswParams params_;
    mutable std::shared_mutex mu_;
    std::unordered_map<VectorId, Vector> vectors_;
};

}  // namespace vecdb
