// =============================================================================
// test_hnsw.cpp: unit tests for the HNSW graph DATA STRUCTURE
// =============================================================================
//
// PURPOSE
//   Checks the graph's building blocks, independent of the algorithms that
//   use them: parameter validation, nodes and their levels, per-layer
//   adjacency lists and degree limits, the edge rules (no self loops, no
//   duplicates, both directions or neither), entry point / max layer
//   tracking, the random level distribution, and the inspection tools
//   (stats, describe, check_invariants).
//
// RELATED TESTS
//   test_hnsw_search_insert.cpp  single-layer greedy/beam search, NSW insert
//   test_hnsw_hierarchy.cpp      multi-layer insert() and search()
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vecdb/distance.h"
#include "vecdb/hnsw_index.h"

using namespace vecdb;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

HNSWParams small_params(std::size_t dim = 2, std::size_t M = 4) {
    HNSWParams p;
    p.dim = dim;
    p.M = M;  // M0 defaults to 2 * M
    return p;
}

std::vector<NodeId> list_of(std::span<const NodeId> s) { return {s.begin(), s.end()}; }

// A small hand-built graph used by several tests:
//
//   layer 2:  n0
//   layer 1:  n0 -- n2
//   layer 0:  n0 -- n1 -- n2 -- n3      (plus n0 -- n2)
//
// Levels: n0 = 2, n1 = 0, n2 = 1, n3 = 0. All edges bidirectional.
HNSWIndex make_demo_graph() {
    HNSWIndex g(small_params());
    g.add_node(100, {0.f, 0.f}, 2);
    g.add_node(101, {1.f, 0.f}, 0);
    g.add_node(102, {2.f, 0.f}, 1);
    g.add_node(103, {3.f, 0.f}, 0);
    g.connect(0, 1, 0);
    g.connect(1, 2, 0);
    g.connect(2, 3, 0);
    g.connect(0, 2, 0);
    g.connect(0, 2, 1);
    return g;
}

}  // namespace

// ============================================================================
// Construction and parameters
// ============================================================================

TEST(HNSWGraph, StartsEmpty) {
    HNSWIndex g(small_params());
    EXPECT_EQ(g.size(), 0u);
    EXPECT_TRUE(g.empty());
    EXPECT_EQ(g.max_layer(), -1);
    EXPECT_FALSE(g.entry_point().has_value());
    EXPECT_TRUE(g.stats().empty());
    EXPECT_TRUE(g.check_invariants().empty());
    EXPECT_NE(g.describe().find("empty"), std::string::npos);
}

TEST(HNSWGraph, InvalidParametersThrow) {
    auto with = [](auto change) {
        HNSWParams p = small_params();
        change(p);
        return p;
    };
    EXPECT_THROW(HNSWIndex(with([](HNSWParams& p) { p.dim = 0; })), std::invalid_argument);
    EXPECT_THROW(HNSWIndex(with([](HNSWParams& p) { p.M = 1; })), std::invalid_argument);
    EXPECT_THROW(HNSWIndex(with([](HNSWParams& p) { p.M0 = 3; })), std::invalid_argument);  // < M
    EXPECT_THROW(HNSWIndex(with([](HNSWParams& p) { p.max_level = -1; })), std::invalid_argument);
    EXPECT_THROW(HNSWIndex(with([](HNSWParams& p) { p.max_level = 32; })), std::invalid_argument);
}

TEST(HNSWGraph, MaxDegreePerLayer) {
    HNSWIndex g(small_params(2, 4));
    EXPECT_EQ(g.max_degree(0), 8u);  // M0 defaults to 2 * M
    EXPECT_EQ(g.max_degree(1), 4u);
    EXPECT_EQ(g.max_degree(5), 4u);

    HNSWParams p = small_params(2, 4);
    p.M0 = 6;
    HNSWIndex explicit_m0(p);
    EXPECT_EQ(explicit_m0.max_degree(0), 6u);
}

// ============================================================================
// Nodes and levels
// ============================================================================

TEST(HNSWGraph, NodeHasOneEmptyListPerLayer) {
    HNSWIndex g(small_params());
    const NodeId n = g.add_node(7, {1.f, 2.f}, 3);
    EXPECT_EQ(n, 0u);
    EXPECT_EQ(g.level(n), 3);
    for (int layer = 0; layer <= 3; ++layer) EXPECT_TRUE(g.neighbors(n, layer).empty());
    EXPECT_THROW(g.neighbors(n, 4), std::out_of_range);   // above its level
    EXPECT_THROW(g.neighbors(n, -1), std::out_of_range);
}

TEST(HNSWGraph, NodeIdsAreDenseAndMapToVectorIds) {
    HNSWIndex g(small_params());
    EXPECT_EQ(g.add_node(900, {1.f, 0.f}, 0), 0u);
    EXPECT_EQ(g.add_node(5, {0.f, 1.f}, 0), 1u);
    EXPECT_EQ(g.external_id(0), 900u);
    EXPECT_EQ(g.external_id(1), 5u);
    EXPECT_EQ(g.node_of(5), 1u);
    EXPECT_FALSE(g.node_of(6).has_value());
    EXPECT_THROW(g.external_id(2), std::out_of_range);
    EXPECT_THROW(g.level(2), std::out_of_range);
}

TEST(HNSWGraph, ReusesVectorStorageAndDistances) {
    HNSWIndex g(small_params(3));
    g.add_node(1, {1.f, 2.f, 3.f}, 0);
    g.add_node(2, {4.f, 6.f, 3.f}, 0);
    auto v = g.vector(1);
    EXPECT_EQ(std::vector<float>(v.begin(), v.end()), (std::vector<float>{4.f, 6.f, 3.f}));
    // Same distance function ExactIndex uses.
    EXPECT_FLOAT_EQ(g.distance(0, 1), l2_squared({1.f, 2.f, 3.f}, {4.f, 6.f, 3.f}));
    EXPECT_FLOAT_EQ(g.distance(Vector{1.f, 2.f, 4.f}, 0), 1.f);
}

TEST(HNSWGraph, CosineMetricIsUsedForDistances) {
    HNSWParams p = small_params();
    p.metric = Metric::Cosine;
    HNSWIndex g(p);
    g.add_node(1, {1.f, 0.f}, 0);
    g.add_node(2, {0.f, 5.f}, 0);
    EXPECT_NEAR(g.distance(0, 1), 1.f, 1e-6f);
    EXPECT_THROW(g.add_node(3, {0.f, 0.f}, 0), std::invalid_argument);  // zero vector
}

TEST(HNSWGraph, RejectsInvalidNodesWithoutChangingAnything) {
    HNSWIndex g(small_params());
    g.add_node(1, {1.f, 1.f}, 1);
    EXPECT_THROW(g.add_node(2, {1.f}), std::invalid_argument);           // dimension
    EXPECT_THROW(g.add_node(1, {2.f, 2.f}), std::invalid_argument);      // duplicate ID
    EXPECT_THROW(g.add_node(3, {kNaN, 0.f}), std::invalid_argument);     // NaN
    EXPECT_THROW(g.add_node(4, {1.f, 1.f}, -1), std::invalid_argument);  // level < 0
    EXPECT_THROW(g.add_node(4, {1.f, 1.f}, 17), std::invalid_argument);  // level > cap
    EXPECT_EQ(g.size(), 1u);
    EXPECT_EQ(g.max_layer(), 1);
    EXPECT_TRUE(g.check_invariants().empty());
}

TEST(HNSWGraph, RejectedNodeDoesNotConsumeARandomLevel) {
    // Failed add_node() calls must not advance the level generator, or the
    // shape of the graph would depend on which calls happened to fail.
    HNSWIndex with_failures(small_params()), clean(small_params());
    for (VectorId id = 0; id < 200; ++id) {
        if (id % 3 == 0) {
            EXPECT_THROW(with_failures.add_node(10'000 + id, {kNaN, 0.f}), std::invalid_argument);
        }
        with_failures.add_node(id, {static_cast<float>(id), 1.f});
        clean.add_node(id, {static_cast<float>(id), 1.f});
    }
    for (NodeId n = 0; n < 200; ++n) EXPECT_EQ(with_failures.level(n), clean.level(n)) << n;
}

// ============================================================================
// Entry point and max layer
// ============================================================================

TEST(HNSWGraph, FirstNodeBecomesEntryPoint) {
    HNSWIndex g(small_params());
    g.add_node(10, {0.f, 0.f}, 0);
    EXPECT_EQ(g.entry_point(), 0u);
    EXPECT_EQ(g.max_layer(), 0);
}

TEST(HNSWGraph, HigherNodeTakesOverEntryPoint) {
    HNSWIndex g(small_params());
    g.add_node(10, {0.f, 0.f}, 1);
    g.add_node(11, {1.f, 0.f}, 3);  // higher: new entry point
    EXPECT_EQ(g.entry_point(), 1u);
    EXPECT_EQ(g.max_layer(), 3);
}

TEST(HNSWGraph, EqualOrLowerNodeKeepsEntryPoint) {
    HNSWIndex g(small_params());
    g.add_node(10, {0.f, 0.f}, 2);
    g.add_node(11, {1.f, 0.f}, 2);  // tie: keep the first
    g.add_node(12, {2.f, 0.f}, 0);  // lower: keep
    EXPECT_EQ(g.entry_point(), 0u);
    EXPECT_EQ(g.max_layer(), 2);
}

TEST(HNSWGraph, LayerSizesCountNodesAtOrAboveEachLayer) {
    HNSWIndex g = make_demo_graph();  // levels 2, 0, 1, 0
    EXPECT_EQ(g.layer_size(0), 4u);
    EXPECT_EQ(g.layer_size(1), 2u);
    EXPECT_EQ(g.layer_size(2), 1u);
    EXPECT_EQ(g.layer_size(3), 0u);
}

// ============================================================================
// Edges / adjacency lists
// ============================================================================

TEST(HNSWGraph, AddEdgeIsDirected) {
    HNSWIndex g(small_params());
    g.add_node(1, {0.f, 0.f}, 0);
    g.add_node(2, {1.f, 0.f}, 0);
    g.add_edge(0, 1, 0);
    EXPECT_TRUE(g.has_edge(0, 1, 0));
    EXPECT_FALSE(g.has_edge(1, 0, 0));
    EXPECT_EQ(list_of(g.neighbors(0, 0)), (std::vector<NodeId>{1}));
}

TEST(HNSWGraph, ConnectAddsBothDirections) {
    HNSWIndex g = make_demo_graph();
    EXPECT_TRUE(g.has_edge(0, 2, 1));
    EXPECT_TRUE(g.has_edge(2, 0, 1));
    EXPECT_EQ(list_of(g.neighbors(0, 0)), (std::vector<NodeId>{1, 2}));
    EXPECT_EQ(list_of(g.neighbors(2, 0)), (std::vector<NodeId>{1, 3, 0}));
}

TEST(HNSWGraph, LayersHaveSeparateAdjacencyLists) {
    HNSWIndex g = make_demo_graph();
    EXPECT_EQ(list_of(g.neighbors(0, 2)), (std::vector<NodeId>{}));
    EXPECT_EQ(list_of(g.neighbors(0, 1)), (std::vector<NodeId>{2}));
    EXPECT_EQ(list_of(g.neighbors(0, 0)), (std::vector<NodeId>{1, 2}));
}

TEST(HNSWGraph, EdgeRequiresBothNodesOnTheLayer) {
    HNSWIndex g = make_demo_graph();
    EXPECT_THROW(g.add_edge(0, 1, 1), std::out_of_range);  // n1 only reaches layer 0
    EXPECT_THROW(g.add_edge(1, 0, 1), std::out_of_range);
    EXPECT_THROW(g.add_edge(0, 99, 0), std::out_of_range);  // unknown node
    EXPECT_THROW(g.connect(0, 3, 2), std::out_of_range);
}

TEST(HNSWGraph, RejectsSelfLoopsAndDuplicates) {
    HNSWIndex g = make_demo_graph();
    EXPECT_THROW(g.add_edge(1, 1, 0), std::invalid_argument);
    EXPECT_THROW(g.add_edge(0, 1, 0), std::invalid_argument);  // already there
    EXPECT_THROW(g.connect(2, 2, 0), std::invalid_argument);
    EXPECT_TRUE(g.check_invariants().empty());
}

TEST(HNSWGraph, DegreeLimitIsEnforced) {
    HNSWIndex g(small_params(1, 2));  // M = 2 above layer 0, M0 = 4 on layer 0
    for (VectorId id = 0; id < 6; ++id) g.add_node(id, {static_cast<float>(id)}, 1);
    for (NodeId to = 1; to <= 4; ++to) g.add_edge(0, to, 0);
    EXPECT_THROW(g.add_edge(0, 5, 0), std::length_error);  // layer 0 full at 4
    g.add_edge(0, 1, 1);
    g.add_edge(0, 2, 1);
    EXPECT_THROW(g.add_edge(0, 3, 1), std::length_error);  // layer 1 full at 2
    EXPECT_EQ(g.neighbors(0, 0).size(), 4u);
    EXPECT_EQ(g.neighbors(0, 1).size(), 2u);
}

TEST(HNSWGraph, FailedConnectAddsNeitherDirection) {
    HNSWIndex g(small_params());
    g.add_node(1, {0.f, 0.f}, 0);
    g.add_node(2, {1.f, 0.f}, 0);
    g.add_edge(1, 0, 0);  // only b -> a exists
    EXPECT_THROW(g.connect(0, 1, 0), std::invalid_argument);
    EXPECT_FALSE(g.has_edge(0, 1, 0));  // a -> b must not have been added
}

TEST(HNSWGraph, SetNeighborsReplacesTheList) {
    HNSWIndex g = make_demo_graph();
    g.set_neighbors(2, 0, {3, 1});
    EXPECT_EQ(list_of(g.neighbors(2, 0)), (std::vector<NodeId>{3, 1}));
    g.set_neighbors(2, 0, {});
    EXPECT_TRUE(g.neighbors(2, 0).empty());
    EXPECT_TRUE(g.check_invariants().empty());
}

TEST(HNSWGraph, InvalidSetNeighborsKeepsOldList) {
    HNSWIndex g = make_demo_graph();
    const auto before = list_of(g.neighbors(2, 0));
    EXPECT_THROW(g.set_neighbors(2, 0, {1, 2}), std::invalid_argument);  // self loop
    EXPECT_THROW(g.set_neighbors(2, 0, {1, 1}), std::invalid_argument);  // duplicate
    EXPECT_THROW(g.set_neighbors(2, 1, {1}), std::out_of_range);         // n1 not on layer 1
    EXPECT_THROW(g.set_neighbors(2, 0, std::vector<NodeId>(9, 0)), std::length_error);
    EXPECT_EQ(list_of(g.neighbors(2, 0)), before);
}

// ============================================================================
// Level distribution
// ============================================================================

TEST(HNSWGraph, RandomLevelsFollowGeometricDistribution) {
    // P(level >= L) = M^-L. With M = 4 and 200,000 draws we expect about
    // 25% at level >= 1, 6.25% at >= 2, 1.56% at >= 3.
    HNSWIndex g(small_params(2, 4));
    constexpr int kDraws = 200'000;
    std::vector<int> at_least(6, 0);
    for (int i = 0; i < kDraws; ++i) {
        const int level = g.random_level();
        ASSERT_GE(level, 0);
        for (int l = 0; l <= std::min(level, 5); ++l) ++at_least[l];
    }
    EXPECT_EQ(at_least[0], kDraws);
    for (int l = 1; l <= 3; ++l) {
        const double expected = std::pow(4.0, -l);
        const double observed = static_cast<double>(at_least[l]) / kDraws;
        EXPECT_NEAR(observed, expected, expected * 0.1) << "level >= " << l;
    }
}

TEST(HNSWGraph, RandomLevelsAreReproduciblePerSeed) {
    HNSWParams a = small_params(), b = small_params(), c = small_params();
    c.seed = 7;
    HNSWIndex ga(a), gb(b), gc(c);
    std::vector<int> la, lb, lc;
    for (int i = 0; i < 1000; ++i) {
        la.push_back(ga.random_level());
        lb.push_back(gb.random_level());
        lc.push_back(gc.random_level());
    }
    EXPECT_EQ(la, lb);  // same seed -> same levels
    EXPECT_NE(la, lc);  // different seed -> different levels
}

TEST(HNSWGraph, RandomLevelRespectsCap) {
    HNSWParams p = small_params(2, 2);  // M = 2: levels grow fastest
    p.max_level = 2;
    HNSWIndex g(p);
    for (int i = 0; i < 50'000; ++i) ASSERT_LE(g.random_level(), 2);
}

TEST(HNSWGraph, ManyRandomNodesBuildAConsistentLayeredStructure) {
    HNSWIndex g(small_params(2, 8));
    for (VectorId id = 0; id < 20'000; ++id) {
        g.add_node(id, {static_cast<float>(id % 100), static_cast<float>(id / 100)});
    }
    EXPECT_TRUE(g.check_invariants().empty());
    // Entry point is on the top layer and the top layer is non-empty.
    ASSERT_TRUE(g.entry_point().has_value());
    EXPECT_EQ(g.level(*g.entry_point()), g.max_layer());
    EXPECT_GE(g.max_layer(), 3);  // ~20000 / 8^4 ≈ 5 nodes expected at layer 4
    // Each layer is a strict subset of the one below, shrinking ~8x.
    for (int layer = 1; layer <= 3; ++layer) {
        const double ratio = static_cast<double>(g.layer_size(layer - 1)) /
                             static_cast<double>(g.layer_size(layer));
        EXPECT_GT(ratio, 6.0) << "layer " << layer;
        EXPECT_LT(ratio, 10.5) << "layer " << layer;
    }
}

// ============================================================================
// Inspection
// ============================================================================

TEST(HNSWGraph, StatsDescribeEachLayer) {
    HNSWIndex g = make_demo_graph();
    const auto s = g.stats();
    ASSERT_EQ(s.size(), 3u);

    // Layer 0: degrees n0=2, n1=2, n2=3, n3=1 -> 8 directed edges.
    EXPECT_EQ(s[0].nodes, 4u);
    EXPECT_EQ(s[0].edges, 8u);
    EXPECT_EQ(s[0].min_degree, 1u);
    EXPECT_EQ(s[0].max_degree, 3u);
    EXPECT_DOUBLE_EQ(s[0].avg_degree, 2.0);
    EXPECT_EQ(s[0].isolated, 0u);

    // Layer 1: n0 <-> n2.
    EXPECT_EQ(s[1].nodes, 2u);
    EXPECT_EQ(s[1].edges, 2u);

    // Layer 2: n0 alone, no edges.
    EXPECT_EQ(s[2].nodes, 1u);
    EXPECT_EQ(s[2].edges, 0u);
    EXPECT_EQ(s[2].isolated, 1u);
}

TEST(HNSWGraph, DemoGraphPassesInvariantChecks) {
    EXPECT_TRUE(make_demo_graph().check_invariants().empty());
}

TEST(HNSWGraph, DescribeShowsEntryPointLayersAndLists) {
    const std::string text = make_demo_graph().describe();
    EXPECT_NE(text.find("entry point: node 0 (id 100), max layer 2"), std::string::npos) << text;
    EXPECT_NE(text.find("node 2 (id 102, level 1)"), std::string::npos) << text;
    EXPECT_NE(text.find("L1: [0]"), std::string::npos) << text;
    EXPECT_NE(text.find("ENTRY"), std::string::npos) << text;
}

TEST(HNSWGraph, DescribeTruncatesLongGraphs) {
    HNSWIndex g(small_params());
    for (VectorId id = 0; id < 30; ++id) g.add_node(id, {static_cast<float>(id), 0.f}, 0);
    EXPECT_NE(g.describe(5).find("... 25 more nodes"), std::string::npos);
}
