// =============================================================================
// test_hnsw_params.cpp: tests for HNSW's tuning parameters
// =============================================================================
//
// PURPOSE
//   Checks that the three knobs in HNSWParams really control the
//   accuracy / speed / memory trade-off they are documented to control:
//     M                more links per node -> higher recall, more graph memory
//     ef_construction  wider insertion search -> better graph, higher recall
//     ef_search        wider query search -> higher recall, more distance work
//   plus the parameter rules (zero is rejected), changing ef_search on a
//   finished index with set_ef_search(), and memory_usage() accounting.
//
// HOW RECALL IS MEASURED
//   recall@k = fraction of the true k nearest neighbors (from ExactIndex)
//   that HNSW returned, averaged over all queries. 1.0 = perfect.
//
// NOTE ON THRESHOLDS
//   Recall comparisons use small margins rather than exact values: the
//   claims tested are "more is better", not specific numbers. Everything is
//   seeded, so the results are identical on every run.

#include <gtest/gtest.h>

#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "vecdb/exact_index.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;

namespace {

// Gaussian random vectors: a hard case for graph search in 32 dimensions
// (no clusters to exploit), so parameter effects are clearly visible.
std::vector<Vector> random_vectors(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    vecdb::PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

HNSWParams params(std::size_t dim, std::size_t M, std::size_t ef_construction,
                  std::size_t ef_search = 50) {
    HNSWParams p;
    p.dim = dim;
    p.M = M;
    p.ef_construction = ef_construction;
    p.ef_search = ef_search;
    return p;
}

HNSWIndex build(const std::vector<Vector>& data, HNSWParams p) {
    HNSWIndex g(p);
    for (VectorId id = 0; id < data.size(); ++id) g.insert(id, data[id]);
    return g;
}

// Shared fixture data: one dataset, its exact answers, built once for the
// whole file because building indexes is the slow part.
struct Workload {
    static constexpr std::size_t kDim = 32;
    static constexpr std::size_t kK = 10;
    std::vector<Vector> data = random_vectors(3000, kDim, 7);
    std::vector<Vector> queries = random_vectors(100, kDim, 8);
    std::vector<std::set<VectorId>> truth;  // exact top-k IDs per query

    Workload() {
        ExactIndex exact(kDim);
        for (VectorId id = 0; id < data.size(); ++id) exact.insert(id, data[id]);
        for (const auto& q : queries) {
            std::set<VectorId> ids;
            for (const auto& r : exact.search(q, kK)) ids.insert(r.id);
            truth.push_back(std::move(ids));
        }
    }
};

const Workload& workload() {
    static const Workload w;
    return w;
}

// Average recall@k of `g` at query breadth `ef`; `distance_work` (optional)
// receives the total distance computations over all queries.
double recall(const HNSWIndex& g, std::size_t ef, std::size_t* distance_work = nullptr) {
    const Workload& w = workload();
    std::size_t hits = 0, work = 0;
    for (std::size_t i = 0; i < w.queries.size(); ++i) {
        SearchStats stats;
        for (const auto& r : g.search(w.queries[i], Workload::kK, ef, &stats)) {
            hits += w.truth[i].count(r.id);
        }
        work += stats.distance_computations;
    }
    if (distance_work) *distance_work = work;
    return static_cast<double>(hits) / static_cast<double>(w.queries.size() * Workload::kK);
}

}  // namespace

// ============================================================================
// Parameter rules
// ============================================================================

TEST(HNSWParamsRules, ZeroEfValuesAreRejected) {
    // A beam of width 0 can hold nothing, so neither ef may be 0.
    EXPECT_THROW(HNSWIndex(params(4, 8, 0)), std::invalid_argument);
    EXPECT_THROW(HNSWIndex(params(4, 8, 100, 0)), std::invalid_argument);
}

TEST(HNSWParamsRules, SmallEfConstructionIsRaisedToM) {
    // ef_construction = 1 is legal: insert widens the beam to M so there are
    // always M candidates to choose neighbors from. The graph must still be
    // consistent and fully linked.
    const auto data = random_vectors(500, 8, 1);
    const HNSWIndex g = build(data, params(8, 8, 1));
    EXPECT_TRUE(g.check_invariants().empty());
    EXPECT_EQ(g.reachable_from_entry(0), g.size());
    for (const auto& layer : g.stats()) {
        // A layer holding a single node (typically the entry point alone on
        // the top layer) has nobody to link to, so it is "isolated" by
        // definition. Every other layer must have no isolated nodes.
        if (layer.nodes > 1) EXPECT_EQ(layer.isolated, 0u) << "layer " << layer.layer;
    }
}

// ============================================================================
// ef_search: query breadth, adjustable on a finished index
// ============================================================================

TEST(HNSWEfSearch, SetEfSearchChangesTheDefault) {
    const auto& w = workload();
    HNSWIndex g = build(w.data, params(Workload::kDim, 8, 100, 10));

    g.set_ef_search(120);
    EXPECT_EQ(g.params().ef_search, 120u);
    // search(q, k) now behaves exactly like an explicit ef = 120.
    for (const auto& q : w.queries) {
        EXPECT_EQ(g.search(q, Workload::kK), g.search(q, Workload::kK, 120));
    }
}

TEST(HNSWEfSearch, ZeroIsRejectedAndLeavesSettingUnchanged) {
    HNSWIndex g(params(4, 8, 100, 33));
    EXPECT_THROW(g.set_ef_search(0), std::invalid_argument);
    EXPECT_EQ(g.params().ef_search, 33u);
}

TEST(HNSWEfSearch, PerQueryEfDoesNotChangeTheDefault) {
    // The `ef` argument of search() overrides the default for one call only.
    const auto& w = workload();
    const HNSWIndex g = build(w.data, params(Workload::kDim, 8, 100, 10));
    const auto before = g.search(w.queries[0], Workload::kK);
    g.search(w.queries[0], Workload::kK, 300);
    EXPECT_EQ(g.params().ef_search, 10u);
    EXPECT_EQ(g.search(w.queries[0], Workload::kK), before);
}

TEST(HNSWEfSearch, LargerEfRaisesRecallAndCostsMoreWork) {
    // On one fixed graph, sweep ef_search. Recall should climb (never drop
    // by more than noise) and the number of distance computations, our
    // speed proxy, should grow with every step.
    const auto& w = workload();
    const HNSWIndex g = build(w.data, params(Workload::kDim, 8, 100));

    double prev_recall = 0;
    std::size_t prev_work = 0;
    for (std::size_t ef : {10, 20, 40, 80, 160, 320}) {
        std::size_t work = 0;
        const double r = recall(g, ef, &work);
        EXPECT_GE(r, prev_recall - 0.01) << "ef " << ef;
        EXPECT_GT(work, prev_work) << "ef " << ef;
        prev_recall = r;
        prev_work = work;
    }
    // The dial covers a real range: low ef is noticeably lossy, high ef is
    // near perfect on this dataset.
    EXPECT_LT(recall(g, 10), 0.9);
    EXPECT_GT(recall(g, 320), 0.97);
}

TEST(HNSWEfSearch, EfAtLeastSizeIsExact) {
    // With ef >= number of vectors the beam can hold the whole graph, so on
    // a connected graph search() returns exactly what ExactIndex returns,
    // including distances and tie order.
    const auto data = random_vectors(400, 8, 3);
    const HNSWIndex g = build(data, params(8, 8, 100));
    ASSERT_EQ(g.reachable_from_entry(0), g.size());

    ExactIndex exact(8);
    for (VectorId id = 0; id < data.size(); ++id) exact.insert(id, data[id]);
    for (const auto& q : random_vectors(20, 8, 4)) {
        EXPECT_EQ(g.search(q, 10, data.size()), exact.search(q, 10));
    }
}

// ============================================================================
// ef_construction: insertion breadth, fixed at build time
// ============================================================================

TEST(HNSWEfConstruction, WiderInsertionSearchBuildsABetterGraph) {
    // Same data, same M, same query ef: only the build-time beam differs.
    // A narrow beam (raised to M = 8) often misses a new node's true
    // neighbors, so later queries find less.
    const auto& w = workload();
    const HNSWIndex narrow = build(w.data, params(Workload::kDim, 8, 8));
    const HNSWIndex wide = build(w.data, params(Workload::kDim, 8, 200));
    const double r_narrow = recall(narrow, 40);
    const double r_wide = recall(wide, 40);
    EXPECT_GT(r_wide, r_narrow + 0.02) << "narrow " << r_narrow << ", wide " << r_wide;
}

// ============================================================================
// M: connectivity, fixed at build time
// ============================================================================

TEST(HNSWM, MoreLinksRaiseRecallAndMemory) {
    const auto& w = workload();
    const HNSWIndex sparse = build(w.data, params(Workload::kDim, 4, 100));
    const HNSWIndex dense = build(w.data, params(Workload::kDim, 32, 100));

    // Accuracy: more paths between regions, so fewer dead ends.
    EXPECT_GT(recall(dense, 40), recall(sparse, 40) + 0.05);

    // Memory: only the graph component depends on M. The vectors and IDs
    // are the same data, so they cost the same.
    const MemoryUsage ms = sparse.memory_usage();
    const MemoryUsage md = dense.memory_usage();
    EXPECT_EQ(ms.vectors, md.vectors);
    EXPECT_EQ(ms.ids, md.ids);
    // Layer 0 dominates the links: up to 8 per node at M = 4, up to 64 at
    // M = 32. Each node also has a fixed overhead (its Node record and list
    // headers) that does not depend on M, so the total grows ~2.4x here
    // (about 437 KB -> 1,070 KB for 3,000 nodes), not 8x.
    EXPECT_GT(md.graph, 2 * ms.graph);
}

TEST(HNSWM, GraphMemoryGrowsWithEveryStepOfM) {
    const auto& w = workload();
    std::size_t prev = 0;
    for (std::size_t M : {4, 8, 16, 32}) {
        const std::size_t graph = build(w.data, params(Workload::kDim, M, 50)).memory_usage().graph;
        EXPECT_GT(graph, prev) << "M " << M;
        prev = graph;
    }
}

TEST(HNSWM, DegreeLimitsFollowM) {
    // The configured limits hold on every layer: M0 = 2M on layer 0, M above.
    const auto& w = workload();
    for (std::size_t M : {4, 12, 24}) {
        const HNSWIndex g = build(w.data, params(Workload::kDim, M, 50));
        for (const auto& layer : g.stats()) {
            const std::size_t limit = layer.layer == 0 ? 2 * M : M;
            EXPECT_LE(layer.max_degree, limit) << "M " << M << ", layer " << layer.layer;
        }
    }
}

// ============================================================================
// memory_usage()
// ============================================================================

TEST(HNSWMemory, EmptyIndexUsesAlmostNothing) {
    const HNSWIndex g(params(16, 8, 100));
    const MemoryUsage m = g.memory_usage();
    EXPECT_EQ(m.vectors, 0u);
    EXPECT_EQ(m.graph, 0u);
}

TEST(HNSWMemory, ComponentsAreConsistent) {
    const auto& w = workload();
    const HNSWIndex g = build(w.data, params(Workload::kDim, 8, 50));
    const MemoryUsage m = g.memory_usage();

    // The float buffer holds n * dim floats, plus at most one doubling of
    // spare capacity.
    const std::size_t raw = w.data.size() * Workload::kDim * sizeof(float);
    EXPECT_GE(m.vectors, raw);
    EXPECT_LE(m.vectors, 2 * raw);

    // Each node stores at least one link and an ID.
    EXPECT_GE(m.graph, w.data.size() * sizeof(NodeId));
    EXPECT_GE(m.ids, w.data.size() * sizeof(VectorId));
    EXPECT_EQ(m.total(), m.vectors + m.ids + m.graph);
}

TEST(HNSWMemory, GrowsWithSize) {
    const auto& w = workload();
    HNSWIndex g(params(Workload::kDim, 8, 50));
    std::size_t prev = g.memory_usage().total();
    for (VectorId id = 0; id < 2000; ++id) {
        g.insert(id, w.data[id]);
        if ((id + 1) % 500 == 0) {
            const std::size_t now = g.memory_usage().total();
            EXPECT_GT(now, prev) << "after " << id + 1 << " inserts";
            prev = now;
        }
    }
}

TEST(HNSWMemory, ReserveRemovesSpareCapacityWithoutChangingTheGraph) {
    // reserve(n) is only a memory/performance hint: the graph and answers
    // must be identical, and the vector buffer must hold exactly n vectors
    // instead of a doubled capacity.
    const auto& w = workload();
    const HNSWIndex grown = build(w.data, params(Workload::kDim, 8, 50));
    HNSWIndex reserved(params(Workload::kDim, 8, 50));
    reserved.reserve(w.data.size());
    for (VectorId id = 0; id < w.data.size(); ++id) reserved.insert(id, w.data[id]);

    EXPECT_EQ(reserved.describe(reserved.size() + 1), grown.describe(grown.size() + 1));
    for (const auto& q : w.queries) EXPECT_EQ(reserved.search(q, 10), grown.search(q, 10));
    EXPECT_EQ(reserved.memory_usage().vectors, w.data.size() * Workload::kDim * sizeof(float));
    EXPECT_LT(reserved.memory_usage().total(), grown.memory_usage().total());
}
