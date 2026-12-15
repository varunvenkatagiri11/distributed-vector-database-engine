// Tests for hierarchical HNSW construction (insert) and search:
//   * randomized level assignment drives the layer structure;
//   * every layer is a degree-limited, navigable graph of its own;
//   * the entry point follows the highest node;
//   * greedy descent through the upper layers lands near the query;
//   * the finished multi-layer graph answers queries like exact search.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "vecdb/distance.h"
#include "vecdb/exact_index.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;

namespace {

std::vector<Vector> random_vectors(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    vecdb::PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

HNSWParams params(std::size_t dim, std::size_t M, std::size_t ef_construction = 100) {
    HNSWParams p;
    p.dim = dim;
    p.M = M;
    p.ef_construction = ef_construction;
    return p;
}

HNSWIndex build(const std::vector<Vector>& data, HNSWParams p) {
    HNSWIndex g(p);
    for (VectorId id = 0; id < data.size(); ++id) g.insert(id, data[id]);
    return g;
}

double recall_at_k(const HNSWIndex& g, const std::vector<Vector>& data,
                   const std::vector<Vector>& queries, std::size_t k, std::size_t ef) {
    ExactIndex exact(data[0].size(), g.metric());
    for (VectorId id = 0; id < data.size(); ++id) exact.insert(id, data[id]);
    std::size_t hits = 0;
    for (const auto& q : queries) {
        std::set<VectorId> truth;
        for (const auto& r : exact.search(q, k)) truth.insert(r.id);
        for (const auto& r : g.search(q, k, ef)) hits += truth.count(r.id);
    }
    return static_cast<double>(hits) / static_cast<double>(queries.size() * k);
}

}  // namespace

// ============================================================================
// Construction: layers, levels, entry point
// ============================================================================

TEST(HNSWHierarchy, BuildsMultipleLayers) {
    const auto data = random_vectors(10'000, 16, 1);
    const HNSWIndex g = build(data, params(16, 8));
    EXPECT_EQ(g.size(), 10'000u);
    EXPECT_GE(g.max_layer(), 3);  // ~10000 / 8^4 ≈ 2.4 nodes expected on layer 4
    EXPECT_TRUE(g.check_invariants().empty());
}

TEST(HNSWHierarchy, LayersShrinkGeometrically) {
    // Levels come from random_level(): each layer should hold ~1/M of the
    // nodes of the layer below.
    const auto data = random_vectors(20'000, 8, 2);
    const HNSWIndex g = build(data, params(8, 8, 40));
    for (int layer = 1; layer <= 2; ++layer) {
        const double ratio = static_cast<double>(g.layer_size(layer - 1)) /
                             static_cast<double>(g.layer_size(layer));
        EXPECT_GT(ratio, 6.0) << "layer " << layer;
        EXPECT_LT(ratio, 10.5) << "layer " << layer;
    }
}

TEST(HNSWHierarchy, EntryPointIsAlwaysOnTheTopLayer) {
    // Check after EVERY insert: the entry point moves exactly when a node is
    // inserted above the current top layer, and never otherwise.
    const auto data = random_vectors(5000, 8, 3);
    HNSWIndex g(params(8, 4, 40));  // small M: higher layers appear sooner
    int changes = 0;
    for (VectorId id = 0; id < data.size(); ++id) {
        const auto old_entry = g.entry_point();
        const int old_top = g.max_layer();
        const NodeId n = g.insert(id, data[id]);
        if (g.level(n) > old_top) {
            EXPECT_EQ(g.entry_point(), n) << "node above the top layer must become entry";
            EXPECT_EQ(g.max_layer(), g.level(n));
            ++changes;
        } else {
            EXPECT_EQ(g.entry_point(), old_entry) << "entry point must not move";
            EXPECT_EQ(g.max_layer(), old_top);
        }
        ASSERT_EQ(g.level(*g.entry_point()), g.max_layer());
    }
    EXPECT_GE(changes, 3);  // the top layer rose several times
}

TEST(HNSWHierarchy, NodesAreLinkedOnEveryLayerTheyReach) {
    const auto data = random_vectors(5000, 16, 4);
    const HNSWIndex g = build(data, params(16, 8));
    for (NodeId n = 0; n < g.size(); ++n) {
        for (int layer = 0; layer <= g.level(n); ++layer) {
            // Only a node alone on its layer may have no links there.
            if (g.layer_size(layer) > 1) {
                ASSERT_FALSE(g.neighbors(n, layer).empty())
                    << "node " << n << " layer " << layer;
            }
        }
    }
}

TEST(HNSWHierarchy, DegreeLimitsDifferByLayer) {
    const auto data = random_vectors(8000, 16, 5);
    const HNSWIndex g = build(data, params(16, 6, 60));  // M = 6, M0 = 12
    const auto s = g.stats();
    ASSERT_GE(s.size(), 2u);
    EXPECT_LE(s[0].max_degree, 12u);
    EXPECT_EQ(s[0].max_degree, 12u);  // layer 0 filled up and was pruned
    for (std::size_t l = 1; l < s.size(); ++l) EXPECT_LE(s[l].max_degree, 6u) << "layer " << l;
    EXPECT_GT(s[1].max_degree, 0u);
}

TEST(HNSWHierarchy, EveryLayerIsReachableFromTheEntryPoint) {
    // Each layer is a navigable graph of its own: a search descending through
    // it must be able to reach any node on it.
    const auto data = random_vectors(10'000, 16, 6);
    const HNSWIndex g = build(data, params(16, 16));
    for (int layer = 0; layer <= g.max_layer(); ++layer) {
        EXPECT_EQ(g.reachable_from_entry(layer), g.layer_size(layer)) << "layer " << layer;
    }
}

TEST(HNSWHierarchy, BuildIsDeterministic) {
    const auto data = random_vectors(2000, 8, 7);
    const HNSWIndex a = build(data, params(8, 8, 50));
    const HNSWIndex b = build(data, params(8, 8, 50));
    ASSERT_EQ(a.max_layer(), b.max_layer());
    ASSERT_EQ(a.entry_point(), b.entry_point());
    for (NodeId n = 0; n < a.size(); ++n) {
        ASSERT_EQ(a.level(n), b.level(n));
        for (int l = 0; l <= a.level(n); ++l) {
            const auto x = a.neighbors(n, l), y = b.neighbors(n, l);
            ASSERT_TRUE(std::equal(x.begin(), x.end(), y.begin(), y.end())) << n << "/" << l;
        }
    }
}

TEST(HNSWHierarchy, DifferentSeedsGiveDifferentHierarchies) {
    const auto data = random_vectors(2000, 8, 8);
    HNSWParams p1 = params(8, 8, 50), p2 = p1;
    p2.seed = 99;
    const HNSWIndex a = build(data, p1), b = build(data, p2);
    std::size_t same_level = 0;
    for (NodeId n = 0; n < a.size(); ++n) same_level += a.level(n) == b.level(n);
    EXPECT_LT(same_level, a.size());  // levels are random, not data-derived
}

TEST(HNSWHierarchy, InvalidInsertChangesNothingAndKeepsLevelSequence) {
    const auto data = random_vectors(300, 4, 9);
    HNSWIndex with_failures(params(4, 4)), clean(params(4, 4));
    for (VectorId id = 0; id < data.size(); ++id) {
        if (id % 10 == 0) {
            EXPECT_THROW(with_failures.insert(50'000 + id, {1.f, 2.f}), std::invalid_argument);
            if (id > 0) {
                EXPECT_THROW(with_failures.insert(0, data[id]), std::invalid_argument);  // dup
            }
        }
        with_failures.insert(id, data[id]);
        clean.insert(id, data[id]);
    }
    ASSERT_EQ(with_failures.size(), clean.size());
    for (NodeId n = 0; n < clean.size(); ++n) ASSERT_EQ(with_failures.level(n), clean.level(n));
    EXPECT_TRUE(with_failures.check_invariants().empty());
}

TEST(HNSWHierarchy, FirstNodeSetsTheTopLayer) {
    HNSWIndex g(params(2, 4));
    const NodeId n = g.insert(1, {1.f, 2.f});
    EXPECT_EQ(g.entry_point(), n);
    EXPECT_EQ(g.max_layer(), g.level(n));
    for (int l = 0; l <= g.level(n); ++l) EXPECT_TRUE(g.neighbors(n, l).empty());
}

// ============================================================================
// Greedy descent and search
// ============================================================================

TEST(HNSWHierarchy, DescentUsesUpperLayersAndLandsNearTheQuery) {
    const auto data = random_vectors(10'000, 16, 10);
    const HNSWIndex g = build(data, params(16, 8));
    ASSERT_GE(g.max_layer(), 2);

    // ef = 1 makes layer 0 a pure greedy walk too, so the result is exactly
    // where the descent leads: it should already be close to the query.
    SearchStats st;
    const auto query = random_vectors(1, 16, 11)[0];
    const auto r = g.search(query, 1, 1, &st);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_GT(st.hops, 0u);

    ExactIndex exact(16);
    for (VectorId id = 0; id < data.size(); ++id) exact.insert(id, data[id]);
    const auto top100 = exact.search(query, 100);
    EXPECT_LE(r[0].distance, top100.back().distance)  // within the true top 100 of 10,000
        << "greedy descent landed far from the query";
}

TEST(HNSWHierarchy, SearchMatchesExactSearch) {
    // The "done" test: a multi-layer graph built by insert() must find the
    // true nearest neighbors.
    const auto data = random_vectors(10'000, 32, 12);
    const HNSWIndex g = build(data, params(32, 16));
    const auto queries = random_vectors(200, 32, 13);
    const double recall = recall_at_k(g, data, queries, 10, 100);
    EXPECT_GE(recall, 0.95) << "recall@10 = " << recall;
}

TEST(HNSWHierarchy, HigherEfNeverHurtsRecall) {
    const auto data = random_vectors(5000, 16, 14);
    const HNSWIndex g = build(data, params(16, 8, 64));
    const auto queries = random_vectors(100, 16, 15);
    double previous = 0;
    for (std::size_t ef : {10u, 40u, 160u}) {
        const double r = recall_at_k(g, data, queries, 10, ef);
        EXPECT_GE(r, previous - 1e-9) << "ef " << ef;
        previous = r;
    }
    EXPECT_GE(previous, 0.97);
}

TEST(HNSWHierarchy, SearchVisitsSmallFractionOfTheGraph) {
    const auto data = random_vectors(20'000, 16, 16);
    const HNSWIndex g = build(data, params(16, 16, 64));
    SearchStats st;
    g.search(random_vectors(1, 16, 17)[0], 10, 64, &st);
    EXPECT_LT(st.distance_computations, g.size() / 5) << st.distance_computations;
}

TEST(HNSWHierarchy, FindsEveryInsertedVectorExactly) {
    const auto data = random_vectors(3000, 8, 18);
    const HNSWIndex g = build(data, params(8, 8, 64));
    for (VectorId id = 0; id < data.size(); id += 97) {
        const auto r = g.search(data[id], 1, 32);
        ASSERT_EQ(r.size(), 1u);
        EXPECT_EQ(r[0].id, id);
        EXPECT_EQ(r[0].distance, 0.f);
    }
}

TEST(HNSWHierarchy, WorksWithCosineMetric) {
    auto data = random_vectors(4000, 16, 19);
    HNSWParams p = params(16, 16);
    p.metric = Metric::Cosine;
    const HNSWIndex g = build(data, p);
    const auto queries = random_vectors(100, 16, 20);
    EXPECT_GE(recall_at_k(g, data, queries, 10, 100), 0.95);
}

TEST(HNSWHierarchy, SearchEdgeCases) {
    HNSWIndex g(params(2, 4));
    EXPECT_TRUE(g.search({0.f, 0.f}, 3).empty());   // empty graph
    g.insert(7, {1.f, 1.f});
    g.insert(8, {2.f, 2.f});
    EXPECT_TRUE(g.search({0.f, 0.f}, 0).empty());   // k == 0
    const auto all = g.search({0.f, 0.f}, 10);       // k > n
    ASSERT_EQ(all.size(), 2u);
    EXPECT_EQ(all[0].id, 7u);
    EXPECT_THROW(g.search({0.f}, 1), std::invalid_argument);
}

// ============================================================================
// HNSW search: heaps, bounds and result contract
// ============================================================================

TEST(HNSWSearch, ResultsAreSortedUniqueAndExactlyK) {
    const auto data = random_vectors(3000, 16, 30);
    const HNSWIndex g = build(data, params(16, 12));
    const auto q = random_vectors(1, 16, 31)[0];
    const auto r = g.search(q, 25, 50);
    ASSERT_EQ(r.size(), 25u);
    std::set<VectorId> ids;
    for (std::size_t i = 0; i < r.size(); ++i) {
        ids.insert(r[i].id);
        if (i > 0) {
            // Closest first; equal distances ordered by ascending ID.
            EXPECT_TRUE(r[i - 1].distance < r[i].distance ||
                        (r[i - 1].distance == r[i].distance && r[i - 1].id < r[i].id));
        }
    }
    EXPECT_EQ(ids.size(), 25u);  // no duplicates
}

TEST(HNSWSearch, ReportedDistancesAreTrueDistances) {
    const auto data = random_vectors(2000, 8, 32);
    const HNSWIndex g = build(data, params(8, 8));
    const auto q = random_vectors(1, 8, 33)[0];
    for (const auto& r : g.search(q, 10, 40)) {
        EXPECT_FLOAT_EQ(r.distance, l2_squared(q, data[r.id])) << r.id;
    }
}

TEST(HNSWSearch, EfSmallerThanKIsRaisedToK) {
    const auto data = random_vectors(1000, 8, 34);
    const HNSWIndex g = build(data, params(8, 8));
    // A result heap of 3 could never return 20 results; search must widen it.
    EXPECT_EQ(g.search(random_vectors(1, 8, 35)[0], 20, 3).size(), 20u);
}

TEST(HNSWSearch, KLargerThanIndexReturnsEveryNode) {
    const auto data = random_vectors(60, 4, 36);
    const HNSWIndex g = build(data, params(4, 8));
    EXPECT_EQ(g.search(random_vectors(1, 4, 37)[0], 500).size(), 60u);
}

TEST(HNSWSearch, ResultHeapAsLargeAsTheIndexGivesExactAnswers) {
    // With ef >= n the bounded search can keep every node, so on a connected
    // graph it must return exactly what brute force returns, IDs and order.
    const auto data = random_vectors(300, 8, 38);
    const HNSWIndex g = build(data, params(8, 8));
    ExactIndex exact(8);
    for (VectorId id = 0; id < data.size(); ++id) exact.insert(id, data[id]);
    for (const auto& q : random_vectors(20, 8, 39)) {
        EXPECT_EQ(g.search(q, 10, 300), exact.search(q, 10));
    }
}

TEST(HNSWSearch, SameQuerySameAnswer) {
    const auto data = random_vectors(2000, 16, 40);
    const HNSWIndex g = build(data, params(16, 8));
    const auto q = random_vectors(1, 16, 41)[0];
    EXPECT_EQ(g.search(q, 10, 32), g.search(q, 10, 32));
}

TEST(HNSWSearch, StatsReflectTheWorkDone) {
    const auto data = random_vectors(10'000, 16, 42);
    const HNSWIndex g = build(data, params(16, 16, 64));
    const auto q = random_vectors(1, 16, 43)[0];
    SearchStats narrow, wide;
    g.search(q, 10, 10, &narrow);
    g.search(q, 10, 200, &wide);
    EXPECT_GT(narrow.hops, 0u);
    EXPECT_GE(narrow.distance_computations, narrow.visited);
    // A bigger result heap explores more of the graph.
    EXPECT_GT(wide.distance_computations, narrow.distance_computations);
    EXPECT_GT(wide.visited, narrow.visited);
}

TEST(HNSWSearch, RecallAtLargerScale) {
    const auto data = random_vectors(30'000, 32, 44);
    const HNSWIndex g = build(data, params(32, 16, 100));
    const auto queries = random_vectors(100, 32, 45);
    EXPECT_GE(recall_at_k(g, data, queries, 10, 128), 0.95);
}
