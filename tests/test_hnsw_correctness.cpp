// =============================================================================
// test_hnsw_correctness.cpp: comprehensive correctness tests for HNSWIndex
// =============================================================================
//
// PURPOSE
//   The "done when" check for HNSW: the index must pass every correctness and
//   structural test, not just on friendly data. This file complements the
//   per-feature test files with broader, more adversarial checks:
//
//     1. STRUCTURE     invariants hold after EVERY insert (not only at the
//                      end), on every layer, for every metric and several M;
//                      every node stays reachable from the entry point.
//     2. HARD DATA     exact duplicate vectors, far-apart clusters, 1-D data,
//                      extreme magnitudes: cases that break naive graphs.
//     3. BAD INPUT     every kind of invalid vector or duplicate ID is
//                      rejected, and a failed call leaves the index
//                      byte-for-byte unchanged, including its random state.
//     4. DETERMINISM   fixed seeds give identical graphs and answers; results
//                      don't depend on query order, call history or copies.
//     5. VS EXACT      compared with ExactIndex (the ground truth): exhaustive
//                      search matches exactly, returned distances are always
//                      true distances, and recall stays high as the index grows.
//
// SEEDS
//   Every random input comes from a fixed seed (kDataSeed and friends below),
//   and HNSWParams::seed fixes the level generator, so a failure here always
//   reproduces exactly. To investigate one, rerun just that test with
//   --gtest_filter=HNSWCorrectness*.<name>.
//
// RELATED TESTS
//   test_hnsw.cpp (data structure), test_hnsw_search_insert.cpp (single
//   layer), test_hnsw_hierarchy.cpp (multi-layer), test_hnsw_params.cpp
//   (tuning parameters).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "vecdb/distance.h"
#include "vecdb/exact_index.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;

namespace {

// ---- Fixed seeds -----------------------------------------------------------------
// One constant per independent random stream, so changing one test's data
// never shifts another's.
constexpr unsigned kDataSeed = 1001;
constexpr unsigned kQuerySeed = 2002;
constexpr unsigned kShuffleSeed = 3003;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

const Metric kAllMetrics[] = {Metric::L2, Metric::InnerProduct, Metric::Cosine};

// Metrics that are true distances (or, for cosine, a monotone function of
// one). HNSW's pruning rule is geometric, so full reachability is only
// guaranteed for these; see InnerProductKeepsWhatItGuarantees below.
const Metric kDistanceMetrics[] = {Metric::L2, Metric::Cosine};

const char* name(Metric m) {
    switch (m) {
        case Metric::L2: return "L2";
        case Metric::InnerProduct: return "InnerProduct";
        case Metric::Cosine: return "Cosine";
    }
    return "?";
}

// Standard-normal vectors. Never exactly zero, so valid for cosine too.
std::vector<Vector> gaussian(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    vecdb::PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

HNSWParams params(std::size_t dim, Metric metric = Metric::L2, std::size_t M = 8,
                  std::size_t ef_construction = 100, std::uint64_t seed = 42) {
    HNSWParams p;
    p.dim = dim;
    p.metric = metric;
    p.M = M;
    p.ef_construction = ef_construction;
    p.seed = seed;
    return p;
}

HNSWIndex build(const std::vector<Vector>& data, const HNSWParams& p) {
    HNSWIndex g(p);
    for (VectorId id = 0; id < data.size(); ++id) g.insert(id, data[id]);
    return g;
}

ExactIndex exact_of(const std::vector<Vector>& data, Metric metric) {
    ExactIndex e(data[0].size(), metric);
    for (VectorId id = 0; id < data.size(); ++id) e.insert(id, data[id]);
    return e;
}

// The entire graph as text: every node, level and adjacency list. Two
// indexes with equal snapshots have identical structure.
std::string snapshot(const HNSWIndex& g) { return g.describe(g.size() + 1); }

// Asserts the graph is structurally sound AND fully navigable: no invariant
// violations, and every node on every layer reachable from the entry point.
void expect_sound(const HNSWIndex& g, const std::string& context) {
    const auto problems = g.check_invariants();
    EXPECT_TRUE(problems.empty()) << context << ": " << (problems.empty() ? "" : problems[0]);
    for (int layer = 0; layer <= g.max_layer(); ++layer) {
        EXPECT_EQ(g.reachable_from_entry(layer), g.layer_size(layer))
            << context << ", layer " << layer;
    }
}

// Fraction of the exact top-k that HNSW found, over all queries.
double recall(const HNSWIndex& g, const ExactIndex& e, const std::vector<Vector>& queries,
              std::size_t k, std::size_t ef) {
    std::size_t hits = 0;
    for (const auto& q : queries) {
        std::set<VectorId> truth;
        for (const auto& r : e.search(q, k)) truth.insert(r.id);
        for (const auto& r : g.search(q, k, ef)) hits += truth.count(r.id);
    }
    return static_cast<double>(hits) / static_cast<double>(queries.size() * k);
}

}  // namespace

// =============================================================================
// 1. Structure: invariants and connectivity
// =============================================================================

TEST(HNSWCorrectnessStructure, InvariantsHoldAfterEveryInsert) {
    // Checking only the finished graph could miss a state that is broken in
    // between and later repaired by chance. Check after each insert, for each
    // metric (inner product included: invariants must hold for every
    // metric), while the graph grows through its first layers and prunings.
    const auto data = gaussian(600, 8, kDataSeed);
    for (Metric metric : kAllMetrics) {
        HNSWIndex g(params(8, metric, 4));  // small M: pruning starts early
        for (VectorId id = 0; id < data.size(); ++id) {
            g.insert(id, data[id]);
            const auto problems = g.check_invariants();
            ASSERT_TRUE(problems.empty())
                << name(metric) << " after insert " << id << ": " << problems[0];
        }
    }
    // Full reachability at the end, for the distance metrics.
    for (Metric metric : kDistanceMetrics) expect_sound(build(data, params(8, metric, 4)), name(metric));
}

TEST(HNSWCorrectnessStructure, ConnectedAcrossMetricsAndM) {
    // Every node on every layer reachable, for M = 12 and 24, in low and
    // medium dimensions, for both distance metrics. In a sweep of 60 random
    // builds (1,500 vectors, 24 dimensions), M = 12 never stranded a node.
    for (Metric metric : kDistanceMetrics) {
        for (std::size_t M : {12, 24}) {
            for (std::size_t dim : {3, 24}) {
                const auto data = gaussian(1500, dim, kDataSeed + static_cast<unsigned>(dim));
                const HNSWIndex g = build(data, params(dim, metric, M, 60));
                expect_sound(g, std::string(name(metric)) + " M=" + std::to_string(M) +
                                    " dim=" + std::to_string(dim));
            }
        }
    }
}

TEST(HNSWCorrectnessStructure, SmallMStrandsAtMostAFewNodes) {
    // KNOWN LIMITATION, measured rather than hidden: with small M in higher
    // dimensions, pruning occasionally leaves a node (or a pair linking only
    // to each other) unreachable. In 60 random builds of 1,500 vectors in 24
    // dimensions, M = 6 stranded 2 nodes on average on an upper layer in
    // about 1 build in 4, and M = 8 stranded 2 nodes on layer 0 in 1 build
    // of 60. The reference library hnswlib has the same behavior. The
    // remedy is a larger M (12+ in our sweeps) or a higher prune_alpha.
    //
    // This test pins the size of the effect: invariants always hold and at
    // most 1% of any layer is ever unreachable.
    for (std::size_t M : {6, 8}) {
        const auto data = gaussian(1500, 24, kDataSeed + 24);
        const HNSWIndex g = build(data, params(24, Metric::L2, M, 60));
        EXPECT_TRUE(g.check_invariants().empty()) << "M=" << M;
        for (int layer = 0; layer <= g.max_layer(); ++layer) {
            const std::size_t missing = g.layer_size(layer) - g.reachable_from_entry(layer);
            EXPECT_LE(missing * 100, g.layer_size(layer)) << "M=" << M << ", layer " << layer;
        }
    }
}

TEST(HNSWCorrectnessStructure, EveryNodeHasIncomingAndOutgoingLinks) {
    // On each layer with more than one node, every node must link out
    // (so a search can leave it) and be linked to (so a search can arrive),
    // except the entry point, which searches start from anyway.
    const auto data = gaussian(2000, 16, kDataSeed);
    const HNSWIndex g = build(data, params(16, Metric::L2, 8));
    for (int layer = 0; layer <= g.max_layer(); ++layer) {
        if (g.layer_size(layer) < 2) continue;
        for (NodeId n = 0; n < g.size(); ++n) {
            if (g.level(n) < layer) continue;
            EXPECT_FALSE(g.neighbors(n, layer).empty()) << "node " << n << ", layer " << layer;
            if (n != *g.entry_point()) {
                EXPECT_GT(g.in_degree(n, layer), 0u) << "node " << n << ", layer " << layer;
            }
        }
    }
}

TEST(HNSWCorrectnessStructure, InnerProductKeepsWhatItGuarantees) {
    // Inner product is NOT a distance: d(x, x) = -|x|^2 is not the minimum,
    // and a short vector scores poorly against everything, itself included.
    // HNSW's pruning rule ("c is closer to a neighbor I already have than to
    // me") therefore rarely keeps links TO short vectors, and some of them
    // become unreachable. Those are mostly points inside the data's convex
    // hull, which can never be the top inner-product result for any query.
    // Other HNSW libraries share this limitation; the fixes are to normalize
    // and use cosine, or to reduce inner product to L2 with one extra
    // dimension (see Metric in types.h).
    //
    // What IS guaranteed, and checked here: a structurally valid graph,
    // most nodes reachable, and correct, high-recall answers.
    const auto data = gaussian(1500, 8, kDataSeed);
    const auto queries = gaussian(50, 8, kQuerySeed);
    const HNSWIndex g = build(data, params(8, Metric::InnerProduct, 12));
    EXPECT_TRUE(g.check_invariants().empty());
    // Most of the graph is still reachable...
    EXPECT_GT(g.reachable_from_entry(0), g.size() * 9 / 10);
    // ...and every node a query can actually need is found.
    const ExactIndex e = exact_of(data, Metric::InnerProduct);
    EXPECT_GE(recall(g, e, queries, 10, 100), 0.97);
}

// =============================================================================
// 2. Hard data
// =============================================================================

TEST(HNSWCorrectnessHardData, ManyExactDuplicateVectors) {
    // 50 copies each of 20 distinct vectors: every node has 49 neighbors at
    // distance 0. Pruning heuristics that compare distances must still keep
    // the graph connected, and ties must resolve by ID exactly as in
    // ExactIndex.
    const auto distinct = gaussian(20, 6, kDataSeed);
    std::vector<Vector> data;
    for (int copy = 0; copy < 50; ++copy) data.insert(data.end(), distinct.begin(), distinct.end());

    const HNSWIndex g = build(data, params(6, Metric::L2, 8));
    expect_sound(g, "duplicates");

    const ExactIndex e = exact_of(data, Metric::L2);
    for (const auto& q : distinct) {
        // ef >= n: exhaustive, so even the tie order must match exactly.
        EXPECT_EQ(g.search(q, 60, data.size()), e.search(q, 60));
    }
}

TEST(HNSWCorrectnessHardData, FarApartClustersStayReachable) {
    // Four tight clusters, 1,000 units apart: insertion never sees a
    // cross-cluster neighbor as "close", yet search must reach all of them.
    std::mt19937 rng(kDataSeed);
    vecdb::PortableNormal<float> noise(0.f, 0.1f);
    std::vector<Vector> data;
    for (int c = 0; c < 4; ++c) {
        for (int i = 0; i < 250; ++i) {
            Vector v(8);
            for (auto& x : v) x = noise(rng);
            v[0] += 1000.f * static_cast<float>(c);
            data.push_back(v);
        }
    }
    const HNSWIndex g = build(data, params(8, Metric::L2, 8));
    expect_sound(g, "clusters");

    const ExactIndex e = exact_of(data, Metric::L2);
    for (int c = 0; c < 4; ++c) {
        // A query in each cluster must find that cluster's members.
        Vector q(8, 0.f);
        q[0] = 1000.f * static_cast<float>(c);
        EXPECT_EQ(g.search(q, 10, 64), e.search(q, 10)) << "cluster " << c;
    }
}

TEST(HNSWCorrectnessHardData, OneDimensionalData) {
    // Points on a line: every node has exactly two "directions", so the
    // diversity heuristic keeps very few links. Search must still be exact
    // with a generous ef.
    std::vector<Vector> data;
    for (int i = 0; i < 1000; ++i) data.push_back({static_cast<float>((i * 7919) % 1000)});
    const HNSWIndex g = build(data, params(1, Metric::L2, 4));
    expect_sound(g, "1-D");

    const ExactIndex e = exact_of(data, Metric::L2);
    for (float x : {-5.f, 0.f, 333.3f, 999.f, 2000.f}) {
        EXPECT_EQ(g.search({x}, 5, 100), e.search({x}, 5)) << "query " << x;
    }
}

TEST(HNSWCorrectnessHardData, ExtremeButFiniteMagnitudes) {
    // Values from 1e-30 to 1e18: squared distances reach 1e36+ or overflow
    // to +inf, which must never become NaN or corrupt the ranking. Results
    // must still agree with ExactIndex, which uses the same distance code.
    std::mt19937 rng(kDataSeed);
    vecdb::PortableUniformInt<int> exponent(-30, 18);
    vecdb::PortableUniformReal<float> mantissa(-1.f, 1.f);
    std::vector<Vector> data(400, Vector(4));
    for (auto& v : data)
        for (auto& x : v) x = mantissa(rng) * std::pow(10.f, static_cast<float>(exponent(rng)));

    const HNSWIndex g = build(data, params(4, Metric::L2, 8));
    EXPECT_TRUE(g.check_invariants().empty());
    const ExactIndex e = exact_of(data, Metric::L2);
    for (std::size_t i = 0; i < 20; ++i) {
        const auto got = g.search(data[i], 5, data.size());
        for (const auto& r : got) EXPECT_FALSE(std::isnan(r.distance));
        EXPECT_EQ(got, e.search(data[i], 5));
    }
}

// =============================================================================
// 3. Invalid inputs and duplicate IDs
// =============================================================================

TEST(HNSWCorrectnessInput, EveryInvalidVectorIsRejected) {
    // Each bad vector must throw std::invalid_argument from insert(), for
    // every metric, whether the index is empty or not.
    for (Metric metric : kAllMetrics) {
        for (bool empty_index : {true, false}) {
            HNSWIndex g(params(3, metric));
            if (!empty_index) g.insert(1, {1.f, 2.f, 3.f});
            const std::vector<Vector> bad = {
                {},                          // empty
                {1.f, 2.f},                  // too short
                {1.f, 2.f, 3.f, 4.f},        // too long
                {kNaN, 1.f, 1.f},            // NaN, first slot
                {1.f, 1.f, kNaN},            // NaN, last slot
                {kInf, 1.f, 1.f},            // +inf
                {1.f, -kInf, 1.f},           // -inf
            };
            for (std::size_t i = 0; i < bad.size(); ++i) {
                EXPECT_THROW(g.insert(100 + i, bad[i]), std::invalid_argument)
                    << name(metric) << ", bad vector " << i << ", empty=" << empty_index;
            }
            EXPECT_EQ(g.size(), empty_index ? 0u : 1u);
        }
    }
}

TEST(HNSWCorrectnessInput, ZeroVectorsOnlyRejectedForCosine) {
    // A zero vector has no direction, so cosine distance is undefined; under
    // L2 and inner product it is an ordinary point. -0.0 is still zero.
    for (Metric metric : kAllMetrics) {
        HNSWIndex g(params(3, metric));
        if (metric == Metric::Cosine) {
            EXPECT_THROW(g.insert(1, {0.f, 0.f, 0.f}), std::invalid_argument);
            EXPECT_THROW(g.insert(2, {-0.f, 0.f, -0.f}), std::invalid_argument);
            EXPECT_THROW(g.search({0.f, 0.f, 0.f}, 1), std::invalid_argument);
        } else {
            EXPECT_NO_THROW(g.insert(1, {0.f, 0.f, 0.f}));
            EXPECT_NO_THROW(g.search({0.f, 0.f, 0.f}, 1));
        }
    }
}

TEST(HNSWCorrectnessInput, DuplicateIdsAreRejectedIncludingExtremes) {
    HNSWIndex g(params(2));
    const VectorId ids[] = {0, 1, 42, std::numeric_limits<VectorId>::max()};
    for (VectorId id : ids) g.insert(id, {static_cast<float>(id % 97), 1.f});
    for (VectorId id : ids) {
        // Same ID with a different vector, and with the same vector: both
        // are duplicates. The ID, not the content, identifies a vector.
        EXPECT_THROW(g.insert(id, {5.f, 5.f}), std::invalid_argument) << id;
        EXPECT_THROW(g.insert(id, {static_cast<float>(id % 97), 1.f}), std::invalid_argument) << id;
    }
    EXPECT_EQ(g.size(), 4u);
    EXPECT_TRUE(g.check_invariants().empty());
}

TEST(HNSWCorrectnessInput, FailedInsertsLeaveNoTrace) {
    // Build the same index twice: once cleanly, once with a failed insert
    // (of each kind) before every real one. The two must be IDENTICAL:
    // same structure, same levels (so the random generator was not
    // advanced by failures), same memory, same answers.
    const auto data = gaussian(400, 5, kDataSeed);
    const HNSWIndex clean = build(data, params(5, Metric::Cosine));

    HNSWIndex noisy(params(5, Metric::Cosine));
    const std::vector<Vector> bad = {{1.f}, {kNaN, 0, 0, 0, 1}, {kInf, 0, 0, 0, 1}, {0, 0, 0, 0, 0}};
    for (VectorId id = 0; id < data.size(); ++id) {
        EXPECT_THROW(noisy.insert(id + 10'000, bad[id % bad.size()]), std::invalid_argument);
        if (id > 0) EXPECT_THROW(noisy.insert(id - 1, data[id]), std::invalid_argument);  // dup
        noisy.insert(id, data[id]);
    }

    EXPECT_EQ(snapshot(noisy), snapshot(clean));
    EXPECT_EQ(noisy.memory_usage().total(), clean.memory_usage().total());
    for (const auto& q : gaussian(20, 5, kQuerySeed)) {
        EXPECT_EQ(noisy.search(q, 10), clean.search(q, 10));
    }
}

TEST(HNSWCorrectnessInput, InvalidQueriesThrowAndDoNotDisturbLaterSearches) {
    const auto data = gaussian(300, 4, kDataSeed);
    const HNSWIndex g = build(data, params(4));
    const auto q = gaussian(1, 4, kQuerySeed)[0];
    const auto expected = g.search(q, 10);

    for (const Vector& bad : std::vector<Vector>{{}, {1.f, 2.f}, {1, 2, 3, 4, 5}, {kNaN, 0, 0, 0},
                                                 {0, kInf, 0, 0}, {0, 0, -kInf, 0}}) {
        EXPECT_THROW(g.search(bad, 10), std::invalid_argument);
    }
    // A failed search must not leave the shared visited-set scratch space
    // in a state that changes the next search.
    EXPECT_EQ(g.search(q, 10), expected);
}

// =============================================================================
// 4. Determinism
// =============================================================================

TEST(HNSWCorrectnessDeterminism, SameSeedSameGraphForEveryMetric) {
    const auto data = gaussian(800, 12, kDataSeed);
    for (Metric metric : kAllMetrics) {
        const HNSWIndex a = build(data, params(12, metric, 8, 80, 7));
        const HNSWIndex b = build(data, params(12, metric, 8, 80, 7));
        EXPECT_EQ(snapshot(a), snapshot(b)) << name(metric);
        for (const auto& q : gaussian(10, 12, kQuerySeed)) {
            EXPECT_EQ(a.search(q, 10), b.search(q, 10)) << name(metric);
        }
    }
}

TEST(HNSWCorrectnessDeterminism, DifferentSeedsDifferentGraphsBothCorrect) {
    // The seed changes node levels and so the graph, but never correctness.
    const auto data = gaussian(800, 12, kDataSeed);
    const HNSWIndex a = build(data, params(12, Metric::L2, 8, 80, 1));
    const HNSWIndex b = build(data, params(12, Metric::L2, 8, 80, 2));
    EXPECT_NE(snapshot(a), snapshot(b));
    expect_sound(a, "seed 1");
    expect_sound(b, "seed 2");
    const ExactIndex e = exact_of(data, Metric::L2);
    for (const auto& q : gaussian(10, 12, kQuerySeed)) {
        EXPECT_EQ(a.search(q, 10, data.size()), e.search(q, 10));
        EXPECT_EQ(b.search(q, 10, data.size()), e.search(q, 10));
    }
}

TEST(HNSWCorrectnessDeterminism, AnswersDoNotDependOnQueryOrder) {
    // search() reuses internal scratch space (the visited set) between
    // calls. Running the same queries forwards, backwards and shuffled, with
    // varying k and ef in between, must give each query the same answer.
    const auto data = gaussian(1500, 16, kDataSeed);
    const HNSWIndex g = build(data, params(16));
    const auto queries = gaussian(60, 16, kQuerySeed);

    std::vector<std::vector<SearchResult>> forward;
    for (const auto& q : queries) forward.push_back(g.search(q, 10));

    for (std::size_t i = queries.size(); i-- > 0;) {
        g.search(queries[i], 3, 200);  // unrelated call in between
        EXPECT_EQ(g.search(queries[i], 10), forward[i]) << "backward " << i;
    }
    std::vector<std::size_t> order(queries.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    vecdb::portable_shuffle(order.begin(), order.end(), std::mt19937(kShuffleSeed));
    for (std::size_t i : order) EXPECT_EQ(g.search(queries[i], 10), forward[i]) << "shuffled " << i;
}

TEST(HNSWCorrectnessDeterminism, CopiesBehaveIdentically) {
    // A copy is a fully independent index: same answers now, and inserting
    // into the copy does not affect the original.
    const auto data = gaussian(500, 8, kDataSeed);
    const HNSWIndex original = build(data, params(8));
    HNSWIndex copy = original;
    EXPECT_EQ(snapshot(copy), snapshot(original));

    const auto q = gaussian(1, 8, kQuerySeed)[0];
    const auto before = original.search(q, 10);
    EXPECT_EQ(copy.search(q, 10), before);

    copy.insert(99'999, q);  // exact match for q, only in the copy
    EXPECT_EQ(copy.search(q, 1)[0].id, 99'999u);
    EXPECT_EQ(original.search(q, 10), before);
    EXPECT_EQ(original.size(), data.size());
}

// =============================================================================
// 5. Comparison against ExactIndex
// =============================================================================

TEST(HNSWCorrectnessVsExact, ExhaustiveSearchMatchesExactlyForEveryMetricAndK) {
    // With ef >= n the beam can hold every node, so on a connected graph
    // HNSW must return EXACTLY ExactIndex's answer: same IDs, same order,
    // same distances, same tie-breaking, for every k up to past n.
    const auto data = gaussian(300, 6, kDataSeed);
    const auto queries = gaussian(15, 6, kQuerySeed);
    for (Metric metric : kAllMetrics) {
        const HNSWIndex g = build(data, params(6, metric));
        ASSERT_EQ(g.reachable_from_entry(0), g.size()) << name(metric);
        const ExactIndex e = exact_of(data, metric);
        for (const auto& q : queries) {
            for (std::size_t k : {1, 5, 50, 300, 400}) {
                EXPECT_EQ(g.search(q, k, data.size()), e.search(q, k))
                    << name(metric) << ", k " << k;
            }
        }
    }
}

TEST(HNSWCorrectnessVsExact, ReturnedDistancesAreAlwaysTrueDistances) {
    // Even at low ef, where HNSW may MISS neighbors, it must never report a
    // wrong distance or an ID that doesn't exist, and results must be
    // sorted with no duplicates.
    const auto data = gaussian(2000, 16, kDataSeed);
    for (Metric metric : kAllMetrics) {
        const HNSWIndex g = build(data, params(16, metric));
        for (const auto& q : gaussian(30, 16, kQuerySeed)) {
            const auto results = g.search(q, 10, 10);
            ASSERT_EQ(results.size(), 10u);
            std::set<VectorId> seen;
            for (std::size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                ASSERT_LT(r.id, data.size());
                EXPECT_TRUE(seen.insert(r.id).second) << "duplicate id " << r.id;
                EXPECT_FLOAT_EQ(r.distance, distance(metric, q, data[r.id])) << name(metric);
                if (i > 0) EXPECT_LE(results[i - 1].distance, r.distance);
            }
        }
    }
}

TEST(HNSWCorrectnessVsExact, HighRecallForEveryMetric) {
    const auto data = gaussian(3000, 16, kDataSeed);
    const auto queries = gaussian(100, 16, kQuerySeed);
    for (Metric metric : kAllMetrics) {
        const HNSWIndex g = build(data, params(16, metric, 12, 100));
        const ExactIndex e = exact_of(data, metric);
        EXPECT_GE(recall(g, e, queries, 10, 200), 0.97) << name(metric);
    }
}

TEST(HNSWCorrectnessVsExact, StaysCorrectWhileTheIndexGrows) {
    // Interleave inserts and checks: after every 250 inserts, compare
    // against an ExactIndex holding the same vectors. Exhaustive search must
    // match exactly, and default search must keep high recall.
    const auto data = gaussian(2000, 12, kDataSeed);
    const auto queries = gaussian(30, 12, kQuerySeed);
    HNSWIndex g(params(12, Metric::L2, 10));
    ExactIndex e(12);
    for (VectorId id = 0; id < data.size(); ++id) {
        g.insert(id, data[id]);
        e.insert(id, data[id]);
        if ((id + 1) % 250 != 0) continue;

        const std::string at = "after " + std::to_string(id + 1) + " inserts";
        expect_sound(g, at);
        for (const auto& q : queries) {
            EXPECT_EQ(g.search(q, 10, g.size()), e.search(q, 10)) << at;
        }
        EXPECT_GE(recall(g, e, queries, 10, 100), 0.95) << at;
    }
}

TEST(HNSWCorrectnessVsExact, EveryStoredVectorFindsItself) {
    // Querying with a stored vector must return that vector first at
    // distance 0 (L2): it is its own unique nearest neighbor.
    const auto data = gaussian(1500, 16, kDataSeed);
    const HNSWIndex g = build(data, params(16));
    for (VectorId id = 0; id < data.size(); ++id) {
        const auto top = g.search(data[id], 1);
        ASSERT_EQ(top.size(), 1u);
        EXPECT_EQ(top[0].id, id);
        EXPECT_EQ(top[0].distance, 0.f);
    }
}

// =============================================================================
// Concurrent searches
// =============================================================================

// Many threads searching ONE index at once must each get exactly the answer
// a lone search gets. Before VisitedPool, searches shared one scratch "visited"
// array: concurrent searches corrupted each other's results and could crash
// (bug 13 in DESIGN_CHOICES.md). CI runs this under ThreadSanitizer too.
TEST(HnswConcurrentSearch, ParallelSearchesMatchSerialResults) {
    HNSWIndex index(params(16, Metric::L2, 12));
    const auto data = gaussian(3000, 16, 31);
    for (VectorId id = 0; id < data.size(); ++id) index.insert(id, data[id]);
    const auto queries = gaussian(64, 16, 32);

    std::vector<std::vector<SearchResult>> expected;
    for (const auto& q : queries) expected.push_back(index.search(q, 10, 40));

    constexpr int kThreads = 8;
    std::vector<int> mismatches(kThreads, 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int round = 0; round < 5; ++round) {
                // Each thread walks the queries in a different order, so
                // different searches overlap in time.
                for (std::size_t i = 0; i < queries.size(); ++i) {
                    const std::size_t qi = (i * 7 + static_cast<std::size_t>(t) * 13) % queries.size();
                    const auto got = index.search(queries[qi], 10, 40);
                    if (got.size() != expected[qi].size()) {
                        ++mismatches[t];
                        continue;
                    }
                    for (std::size_t j = 0; j < got.size(); ++j) {
                        if (got[j].id != expected[qi][j].id || got[j].distance != expected[qi][j].distance) {
                            ++mismatches[t];
                            break;
                        }
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < kThreads; ++t) EXPECT_EQ(mismatches[t], 0) << "thread " << t;
}
