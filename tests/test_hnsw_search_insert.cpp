// Tests for the single-layer HNSW algorithms:
//   * greedy_search() and search_layer() on MANUALLY constructed graphs,
//     where the correct path is known in advance;
//   * select_neighbors() (the pruning heuristic);
//   * insert_single_layer(), which builds an NSW graph dynamically, checked
//     for structure (degree limits, reachability) and for search quality
//     (recall against the exact brute-force index).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "vecdb/exact_index.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;

namespace {

HNSWParams params2d(std::size_t M = 4) {
    HNSWParams p;
    p.dim = 2;
    p.M = M;
    return p;
}

// Points 0..n-1 on the x axis, linked as a chain: 0 - 1 - 2 - ... - (n-1).
HNSWIndex make_line(int n) {
    HNSWIndex g(params2d());
    for (int i = 0; i < n; ++i) g.add_node(i, {static_cast<float>(i), 0.f}, 0);
    for (int i = 0; i + 1 < n; ++i) g.connect(i, i + 1, 0);
    return g;
}

// A side x side grid; node (x, y) has NodeId y * side + x and links to its
// 4 axis neighbors.
HNSWIndex make_grid(int side) {
    HNSWIndex g(params2d());
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            g.add_node(y * side + x, {static_cast<float>(x), static_cast<float>(y)}, 0);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            const NodeId n = y * side + x;
            if (x + 1 < side) g.connect(n, n + 1, 0);
            if (y + 1 < side) g.connect(n, n + side, 0);
        }
    return g;
}

// Nodes reachable from the entry point by following layer-0 links.
std::size_t reachable_from_entry(const HNSWIndex& g) {
    if (g.empty()) return 0;
    std::vector<bool> seen(g.size(), false);
    std::queue<NodeId> todo;
    todo.push(*g.entry_point());
    seen[*g.entry_point()] = true;
    std::size_t count = 0;
    while (!todo.empty()) {
        const NodeId n = todo.front();
        todo.pop();
        ++count;
        for (NodeId m : g.neighbors(n, 0)) {
            if (!seen[m]) {
                seen[m] = true;
                todo.push(m);
            }
        }
    }
    return count;
}

std::vector<Vector> random_vectors(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    vecdb::PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

// Fraction of the true top-k (from ExactIndex) that the graph search found.
double recall_at_k(const HNSWIndex& g, const ExactIndex& exact,
                   const std::vector<Vector>& queries, std::size_t k, std::size_t ef) {
    std::size_t hits = 0;
    for (const auto& q : queries) {
        std::set<VectorId> truth;
        for (const auto& r : exact.search(q, k)) truth.insert(r.id);
        for (const auto& r : g.search_single_layer(q, k, ef)) hits += truth.count(r.id);
    }
    return static_cast<double>(hits) / static_cast<double>(queries.size() * k);
}

}  // namespace

// ============================================================================
// Greedy search on manually constructed graphs
// ============================================================================

TEST(GreedySearch, WalksALineToTheNearestNode) {
    HNSWIndex g = make_line(10);
    const auto r = g.greedy_search({7.2f, 0.f}, /*entry=*/0);
    EXPECT_EQ(r.node, 7u);
    EXPECT_NEAR(r.distance, 0.04f, 1e-6f);
    EXPECT_EQ(r.path, (std::vector<NodeId>{0, 1, 2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(r.stats.hops, 7u);
}

TEST(GreedySearch, CanStartFromAnyNode) {
    HNSWIndex g = make_line(10);
    const auto r = g.greedy_search({2.f, 0.f}, /*entry=*/9);
    EXPECT_EQ(r.node, 2u);
    EXPECT_EQ(r.path, (std::vector<NodeId>{9, 8, 7, 6, 5, 4, 3, 2}));
}

TEST(GreedySearch, EntryThatIsAlreadyNearestDoesNotMove) {
    HNSWIndex g = make_line(5);
    const auto r = g.greedy_search({3.1f, 0.f}, 3);
    EXPECT_EQ(r.node, 3u);
    EXPECT_EQ(r.path, (std::vector<NodeId>{3}));
    EXPECT_EQ(r.stats.hops, 0u);
}

TEST(GreedySearch, NavigatesAGridCornerToCorner) {
    HNSWIndex g = make_grid(10);
    const auto r = g.greedy_search({8.9f, 6.1f}, /*entry=*/0);  // start at (0, 0)
    EXPECT_EQ(r.node, 6u * 10 + 9);                               // (9, 6)
    // Every hop moves strictly closer to the query.
    for (std::size_t i = 1; i < r.path.size(); ++i) {
        EXPECT_LT(g.distance(Vector{8.9f, 6.1f}, r.path[i]),
                  g.distance(Vector{8.9f, 6.1f}, r.path[i - 1]));
    }
    EXPECT_EQ(r.stats.hops, 15u);  // Manhattan distance from (0,0) to (9,6)
}

TEST(GreedySearch, StopsAtALocalMinimum) {
    // E(0,0) is the entry, linked only to F(-2,0), which is linked to G(3,0).
    // Query (3,0): G is the true nearest, but reaching it means first moving
    // to F, which is FARTHER from the query. Greedy refuses and stops at E.
    HNSWIndex g(params2d());
    const NodeId E = g.add_node(1, {0.f, 0.f}, 0);
    const NodeId F = g.add_node(2, {-2.f, 0.f}, 0);
    const NodeId G = g.add_node(3, {3.f, 0.f}, 0);
    g.connect(E, F, 0);
    g.connect(F, G, 0);

    const auto r = g.greedy_search({3.f, 0.f}, E);
    EXPECT_EQ(r.node, E);  // stuck: local, not global, minimum

    // Beam search keeps F as a candidate even though it is worse, and so
    // gets around the obstacle.
    const auto beam = g.search_layer({3.f, 0.f}, std::vector<NodeId>{E}, /*ef=*/3);
    ASSERT_FALSE(beam.empty());
    EXPECT_EQ(beam[0].node, G);
}

TEST(GreedySearch, TracksVisitedNodesSoNoneIsMeasuredTwice) {
    // Fully connected graph: every node is a neighbor of every other, so
    // without visited tracking each hop would re-measure all of them.
    HNSWIndex g(params2d(8));
    for (int i = 0; i < 6; ++i) g.add_node(i, {static_cast<float>(i * i), 0.f}, 0);
    for (NodeId a = 0; a < 6; ++a)
        for (NodeId b = a + 1; b < 6; ++b) g.connect(a, b, 0);

    const auto r = g.greedy_search({25.f, 0.f}, 0);
    EXPECT_EQ(r.node, 5u);
    EXPECT_LE(r.stats.visited, 6u);
    EXPECT_EQ(r.stats.distance_computations, r.stats.visited);  // one per node
}

TEST(GreedySearch, CyclesDoNotLoopForever) {
    HNSWIndex g(params2d());
    for (int i = 0; i < 4; ++i) {
        const float a = static_cast<float>(i) * 1.5707963f;  // square on a circle
        g.add_node(i, {std::cos(a), std::sin(a)}, 0);
    }
    for (NodeId i = 0; i < 4; ++i) g.connect(i, (i + 1) % 4, 0);  // 0-1-2-3-0
    const auto r = g.greedy_search({-1.f, 0.1f}, 0);
    EXPECT_EQ(r.node, 2u);  // (-1, 0)
}

TEST(GreedySearch, EqualDistanceNeighborIsNotAMove) {
    HNSWIndex g(params2d());
    g.add_node(1, {-1.f, 0.f}, 0);
    g.add_node(2, {1.f, 0.f}, 0);
    g.connect(0, 1, 0);
    const auto r = g.greedy_search({0.f, 0.f}, 0);  // both at distance 1
    EXPECT_EQ(r.node, 0u);
    EXPECT_EQ(r.stats.hops, 0u);
}

TEST(GreedySearch, FollowsOnlyTheRequestedLayer) {
    // Layer 1 has a long-range link 0 -> 9 that layer 0 does not.
    HNSWIndex g(params2d());
    g.add_node(0, {0.f, 0.f}, 1);
    for (int i = 1; i < 9; ++i) g.add_node(i, {static_cast<float>(i), 0.f}, 0);
    g.add_node(9, {9.f, 0.f}, 1);
    for (int i = 0; i < 9; ++i) g.connect(i, i + 1, 0);
    g.connect(0, 9, 1);

    const auto upper = g.greedy_search({9.f, 0.f}, 0, /*layer=*/1);
    EXPECT_EQ(upper.path, (std::vector<NodeId>{0, 9}));  // one long hop
    const auto lower = g.greedy_search({9.f, 0.f}, 0, /*layer=*/0);
    EXPECT_EQ(lower.path.size(), 10u);                    // nine short hops
}

TEST(GreedySearch, RejectsBadInput) {
    HNSWIndex g = make_line(3);
    EXPECT_THROW(g.greedy_search({1.f}, 0), std::invalid_argument);        // dimension
    EXPECT_THROW(g.greedy_search({1.f, 0.f}, 7), std::out_of_range);       // unknown entry
    EXPECT_THROW(g.greedy_search({1.f, 0.f}, 0, 1), std::out_of_range);    // not on layer 1
}

// ============================================================================
// Beam search (search_layer)
// ============================================================================

TEST(SearchLayer, LargeEfOnAConnectedGraphIsExhaustive) {
    HNSWIndex g = make_grid(8);
    const Vector q{2.3f, 5.6f};
    const auto found = g.search_layer(q, std::vector<NodeId>{0}, /*ef=*/64);
    ASSERT_EQ(found.size(), 64u);
    // Must equal the brute-force ranking by (distance, NodeId).
    std::vector<Candidate> all;
    for (NodeId n = 0; n < 64; ++n) all.push_back({n, g.distance(q, n)});
    std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.node < b.node;
    });
    EXPECT_EQ(found, all);
}

TEST(SearchLayer, ReturnsAtMostEfSortedResults) {
    HNSWIndex g = make_grid(8);
    SearchStats stats;
    const auto found = g.search_layer({7.f, 7.f}, std::vector<NodeId>{0}, 5, 0, &stats);
    ASSERT_EQ(found.size(), 5u);
    EXPECT_EQ(found[0].node, 63u);  // (7, 7) itself
    for (std::size_t i = 1; i < found.size(); ++i) EXPECT_LE(found[i - 1].distance, found[i].distance);
    EXPECT_GT(stats.visited, 0u);
    EXPECT_EQ(stats.visited, stats.distance_computations);
}

TEST(SearchLayer, RejectsBadArguments) {
    HNSWIndex g = make_line(3);
    EXPECT_THROW(g.search_layer({1.f, 0.f}, std::vector<NodeId>{}, 3), std::invalid_argument);
    EXPECT_THROW(g.search_layer({1.f, 0.f}, std::vector<NodeId>{0}, 0), std::invalid_argument);
    EXPECT_THROW(g.search_layer({1.f, 0.f}, std::vector<NodeId>{9}, 3), std::out_of_range);
}

// ============================================================================
// Neighbor selection heuristic
// ============================================================================

TEST(SelectNeighbors, PrefersDiverseDirectionsOverNearDuplicates) {
    // Base at the origin. A (1,0) and B (1.2,0) point the same way; C (0,1.5)
    // points elsewhere. Distances from the base: A=1, B=1.44, C=2.25.
    // B is closer to A (0.04) than to the base (1.44), so A covers it.
    HNSWIndex g(params2d());
    const NodeId A = g.add_node(1, {1.f, 0.f}, 0);
    const NodeId B = g.add_node(2, {1.2f, 0.f}, 0);
    const NodeId C = g.add_node(3, {0.f, 1.5f}, 0);
    const std::vector<Candidate> sorted{{A, 1.f}, {B, 1.44f}, {C, 2.25f}};

    EXPECT_EQ(g.select_neighbors(sorted, 2), (std::vector<NodeId>{A, C}));
    // A plain "closest m" rule would have picked {A, B}.
}

TEST(SelectNeighbors, AlwaysKeepsTheClosestAndRespectsM) {
    HNSWIndex g = make_line(6);  // nodes at x = 0..5
    // Base at x = -1: every node lies "behind" node 0, so only 0 survives.
    std::vector<Candidate> sorted;
    for (NodeId n = 0; n < 6; ++n) sorted.push_back({n, g.distance(Vector{-1.f, 0.f}, n)});
    EXPECT_EQ(g.select_neighbors(sorted, 3), (std::vector<NodeId>{0}));
    EXPECT_TRUE(g.select_neighbors(sorted, 0).empty());
}

// ============================================================================
// Single-layer insertion: building an NSW graph dynamically
// ============================================================================

TEST(NSWInsert, FirstNodeBecomesEntryWithNoLinks) {
    HNSWIndex g(params2d());
    const NodeId n = g.insert_single_layer(10, {1.f, 1.f});
    EXPECT_EQ(g.entry_point(), n);
    EXPECT_TRUE(g.neighbors(n, 0).empty());
}

TEST(NSWInsert, NewNodesAreConnectedInBothDirections) {
    HNSWIndex g(params2d());
    g.insert_single_layer(1, {0.f, 0.f});
    g.insert_single_layer(2, {1.f, 0.f});
    g.insert_single_layer(3, {0.f, 1.f});
    EXPECT_TRUE(g.has_edge(1, 0, 0));
    EXPECT_TRUE(g.has_edge(0, 1, 0));
    EXPECT_TRUE(g.has_edge(2, 0, 0));
    EXPECT_TRUE(g.has_edge(0, 2, 0));
    EXPECT_TRUE(g.check_invariants().empty());
}

TEST(NSWInsert, StaysOnASingleLayer) {
    HNSWIndex g(params2d());
    for (VectorId id = 0; id < 500; ++id) {
        g.insert_single_layer(id, {static_cast<float>(id % 25), static_cast<float>(id / 25)});
    }
    EXPECT_EQ(g.max_layer(), 0);
    for (NodeId n = 0; n < g.size(); ++n) ASSERT_EQ(g.level(n), 0);
}

TEST(NSWInsert, DegreeIsLimitedAndPruningHappens) {
    HNSWParams p;
    p.dim = 8;
    p.M = 4;  // max degree on layer 0 = 8
    p.ef_construction = 40;
    HNSWIndex g(p);
    const auto data = random_vectors(3000, 8, 1);
    for (VectorId id = 0; id < data.size(); ++id) g.insert_single_layer(id, data[id]);

    const auto s = g.stats();
    ASSERT_EQ(s.size(), 1u);
    EXPECT_LE(s[0].max_degree, 8u);
    EXPECT_EQ(s[0].max_degree, 8u);  // some list filled up and was pruned
    EXPECT_EQ(s[0].isolated, 0u);
    EXPECT_TRUE(g.check_invariants().empty());
}

TEST(NSWInsert, EveryNodeIsReachableFromTheEntryPoint) {
    HNSWParams p;
    p.dim = 16;
    p.M = 8;
    p.ef_construction = 64;
    HNSWIndex g(p);
    const auto data = random_vectors(4000, 16, 2);
    for (VectorId id = 0; id < data.size(); ++id) g.insert_single_layer(id, data[id]);
    EXPECT_EQ(reachable_from_entry(g), g.size());
}

TEST(NSWInsert, SeparateClustersStayConnected) {
    // Two tight clusters 1000 units apart. The selection heuristic must keep
    // at least one cross-cluster link, or half the graph would be unreachable.
    HNSWParams p = params2d(4);
    p.ef_construction = 32;
    HNSWIndex g(p);
    std::mt19937 rng(3);
    vecdb::PortableNormal<float> jitter(0.f, 1.f);
    for (VectorId id = 0; id < 600; ++id) {
        const float cx = (id % 2 == 0) ? 0.f : 1000.f;
        g.insert_single_layer(id, {cx + jitter(rng), jitter(rng)});
    }
    EXPECT_EQ(reachable_from_entry(g), g.size());
}

TEST(NSWInsert, SearchFindsTheTrueNeighbors) {
    // The real test of a working NSW graph: approximate search must agree
    // with exact brute force on almost every query.
    constexpr std::size_t kDim = 16, kN = 5000, kQueries = 200, kK = 10;
    HNSWParams p;
    p.dim = kDim;
    p.M = 16;
    p.ef_construction = 100;
    HNSWIndex g(p);
    ExactIndex exact(kDim);
    const auto data = random_vectors(kN, kDim, 4);
    for (VectorId id = 0; id < kN; ++id) {
        g.insert_single_layer(id, data[id]);
        exact.insert(id, data[id]);
    }
    const auto queries = random_vectors(kQueries, kDim, 5);

    const double recall = recall_at_k(g, exact, queries, kK, /*ef=*/100);
    EXPECT_GE(recall, 0.95) << "recall@10 = " << recall;
    // A wider beam can only help.
    EXPECT_GE(recall_at_k(g, exact, queries, kK, 200), recall - 1e-9);
}

TEST(NSWInsert, SearchTouchesOnlyPartOfTheGraph) {
    HNSWParams p;
    p.dim = 16;
    p.M = 16;
    p.ef_construction = 100;
    HNSWIndex g(p);
    const auto data = random_vectors(5000, 16, 6);
    for (VectorId id = 0; id < data.size(); ++id) g.insert_single_layer(id, data[id]);

    SearchStats stats;
    g.search_single_layer(random_vectors(1, 16, 7)[0], 10, 50, &stats);
    EXPECT_LT(stats.distance_computations, g.size() / 2)  // brute force would do 5000
        << stats.distance_computations;
}

TEST(NSWInsert, ExactMatchIsFound) {
    HNSWParams p;
    p.dim = 8;
    p.M = 8;
    HNSWIndex g(p);
    const auto data = random_vectors(2000, 8, 8);
    for (VectorId id = 0; id < data.size(); ++id) g.insert_single_layer(id, data[id]);
    for (VectorId id : {0u, 777u, 1999u}) {
        const auto r = g.search_single_layer(data[id], 1);
        ASSERT_EQ(r.size(), 1u);
        EXPECT_EQ(r[0].id, id);
        EXPECT_EQ(r[0].distance, 0.f);
    }
}

TEST(NSWInsert, BuildIsDeterministic) {
    const auto data = random_vectors(800, 4, 9);
    HNSWParams p;
    p.dim = 4;
    p.M = 4;
    HNSWIndex g1(p), g2(p);
    for (VectorId id = 0; id < data.size(); ++id) {
        g1.insert_single_layer(id, data[id]);
        g2.insert_single_layer(id, data[id]);
    }
    for (NodeId n = 0; n < g1.size(); ++n) {
        const auto l1 = g1.neighbors(n, 0), l2 = g2.neighbors(n, 0);
        ASSERT_TRUE(std::equal(l1.begin(), l1.end(), l2.begin(), l2.end())) << n;
    }
}

TEST(NSWInsert, InvalidInsertLeavesGraphUnchanged) {
    HNSWIndex g(params2d());
    g.insert_single_layer(1, {0.f, 0.f});
    g.insert_single_layer(2, {1.f, 0.f});
    EXPECT_THROW(g.insert_single_layer(1, {5.f, 5.f}), std::invalid_argument);  // duplicate
    EXPECT_THROW(g.insert_single_layer(3, {5.f}), std::invalid_argument);       // dimension
    EXPECT_THROW(g.insert_single_layer(3, {NAN, 0.f}), std::invalid_argument);  // NaN
    EXPECT_EQ(g.size(), 2u);
    EXPECT_EQ(g.neighbors(0, 0).size(), 1u);
    EXPECT_EQ(g.neighbors(1, 0).size(), 1u);
}

TEST(NSWInsert, SearchEdgeCases) {
    HNSWIndex g(params2d());
    EXPECT_TRUE(g.search_single_layer({0.f, 0.f}, 5).empty());  // empty graph
    g.insert_single_layer(1, {0.f, 0.f});
    g.insert_single_layer(2, {3.f, 0.f});
    EXPECT_TRUE(g.search_single_layer({0.f, 0.f}, 0).empty());  // k == 0
    EXPECT_EQ(g.search_single_layer({0.f, 0.f}, 10).size(), 2u);  // k > n
    EXPECT_THROW(g.search_single_layer({0.f}, 1), std::invalid_argument);
}

// ============================================================================
// In-degree tracking and reachability
// ============================================================================

TEST(NSWReachability, InDegreeTracksManualEdges) {
    HNSWIndex g = make_line(4);  // 0 - 1 - 2 - 3
    EXPECT_EQ(g.in_degree(0, 0), 1u);
    EXPECT_EQ(g.in_degree(1, 0), 2u);
    g.add_edge(3, 0, 0);
    EXPECT_EQ(g.in_degree(0, 0), 2u);
    g.set_neighbors(3, 0, {});  // removes 3 -> 2 and 3 -> 0
    EXPECT_EQ(g.in_degree(0, 0), 1u);
    EXPECT_EQ(g.in_degree(2, 0), 1u);
    EXPECT_TRUE(g.check_invariants().empty());
    EXPECT_THROW(g.in_degree(0, 1), std::out_of_range);
}

TEST(NSWReachability, ReachableFromEntryOnManualGraphs) {
    HNSWIndex g(params2d());
    for (int i = 0; i < 4; ++i) g.add_node(i, {static_cast<float>(i), 0.f}, 0);
    g.add_edge(0, 1, 0);
    g.add_edge(1, 2, 0);  // 3 has no incoming link
    EXPECT_EQ(g.reachable_from_entry(0), 3u);
    EXPECT_EQ(g.stats()[0].no_incoming, 1u);
    g.add_edge(2, 3, 0);
    EXPECT_EQ(g.reachable_from_entry(0), 4u);
    EXPECT_EQ(g.stats()[0].no_incoming, 0u);
    EXPECT_EQ(g.reachable_from_entry(1), 0u);  // entry point not on layer 1
}

TEST(NSWReachability, PruningNeverCutsALastIncomingLink) {
    // Small M and 16 dimensions: before last-link protection this
    // configuration stranded ~20 of 3,000 nodes with no incoming link.
    HNSWParams p;
    p.dim = 16;
    p.M = 4;
    p.ef_construction = 64;
    HNSWIndex g(p);
    const auto data = random_vectors(3000, 16, 11);
    for (VectorId id = 0; id < data.size(); ++id) g.insert_single_layer(id, data[id]);
    EXPECT_EQ(g.stats()[0].no_incoming, 0u);
    EXPECT_TRUE(g.check_invariants().empty());  // includes in-degree recount
}

TEST(NSWReachability, BuiltInReachabilityMatchesIndependentBfs) {
    HNSWParams p;
    p.dim = 8;
    p.M = 8;
    HNSWIndex g(p);
    const auto data = random_vectors(2000, 8, 12);
    for (VectorId id = 0; id < data.size(); ++id) g.insert_single_layer(id, data[id]);
    EXPECT_EQ(g.reachable_from_entry(0), reachable_from_entry(g));
    EXPECT_EQ(g.reachable_from_entry(0), g.size());
}

TEST(NSWReachability, FullyReachableAcrossSeedsAndDimensions) {
    // M = 8: every node must be findable, for several datasets.
    for (std::size_t dim : {4u, 32u}) {
        for (unsigned seed = 20; seed < 23; ++seed) {
            HNSWParams p;
            p.dim = dim;
            p.M = 8;
            p.ef_construction = 64;
            HNSWIndex g(p);
            const auto data = random_vectors(2000, dim, seed);
            for (VectorId id = 0; id < data.size(); ++id) g.insert_single_layer(id, data[id]);
            EXPECT_EQ(g.reachable_from_entry(0), g.size()) << "dim " << dim << " seed " << seed;
        }
    }
}
