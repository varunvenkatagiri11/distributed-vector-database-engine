// Tests for ExactIndex::search(): ranking correctness, tie-breaking, k
// handling, metrics, and query validation.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "vecdb/distance.h"
#include "vecdb/exact_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;

namespace {

// Extracts just the IDs, in ranked order, for compact assertions.
std::vector<VectorId> ids_of(const std::vector<SearchResult>& results) {
    std::vector<VectorId> ids;
    for (const auto& r : results) ids.push_back(r.id);
    return ids;
}

// Points on a number line (dim 1) make expected rankings easy to read.
ExactIndex make_line_index() {
    ExactIndex index(1);
    index.insert(100, {0.f});
    index.insert(101, {10.f});
    index.insert(102, {3.f});
    index.insert(103, {-2.f});
    index.insert(104, {7.f});
    return index;
}

}  // namespace

// ---------- Basic ranking ----------

TEST(ExactSearch, ReturnsKClosestInOrder) {
    ExactIndex index = make_line_index();
    // Distances from 2.5: 102->0.25, 100->6.25, 103->20.25, 104->20.25, 101->56.25
    auto results = index.search({2.5f}, 3);
    EXPECT_EQ(ids_of(results), (std::vector<VectorId>{102, 100, 103}));
}

TEST(ExactSearch, ReportsSquaredL2Distances) {
    ExactIndex index = make_line_index();
    auto results = index.search({2.5f}, 2);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_FLOAT_EQ(results[0].distance, 0.25f);
    EXPECT_FLOAT_EQ(results[1].distance, 6.25f);
}

TEST(ExactSearch, ExactMatchComesFirstWithZeroDistance) {
    ExactIndex index = make_line_index();
    auto results = index.search({7.f}, 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0], (SearchResult{104, 0.f}));
}

TEST(ExactSearch, DistancesAreNonDecreasing) {
    ExactIndex index = make_line_index();
    auto results = index.search({4.f}, 5);
    for (std::size_t i = 1; i < results.size(); ++i) {
        EXPECT_LE(results[i - 1].distance, results[i].distance);
    }
}

TEST(ExactSearch, MultiDimensional) {
    ExactIndex index(2);
    index.insert(1, {0.f, 0.f});
    index.insert(2, {1.f, 1.f});
    index.insert(3, {5.f, 5.f});
    index.insert(4, {1.f, 0.f});
    // From (0.9, 0.1): id 4 -> 0.02, id 1 -> 0.82, id 2 -> 0.82, id 3 -> 33.62
    EXPECT_EQ(ids_of(index.search({0.9f, 0.1f}, 4)),
              (std::vector<VectorId>{4, 1, 2, 3}));
}

// ---------- Tie-breaking by ID ----------

TEST(ExactSearch, EqualDistancesOrderedByAscendingId) {
    ExactIndex index(1);
    // Inserted in descending ID order on purpose: ranking must not follow
    // insertion order.
    index.insert(30, {-1.f});
    index.insert(20, {1.f});
    index.insert(10, {-1.f});
    // All three are at distance 1 from 0.
    EXPECT_EQ(ids_of(index.search({0.f}, 3)), (std::vector<VectorId>{10, 20, 30}));
}

TEST(ExactSearch, TieBreakDecidesWhoMakesTheCut) {
    ExactIndex index(1);
    index.insert(9, {2.f});
    index.insert(4, {-2.f});
    index.insert(7, {2.f});
    // Three-way tie for 2 slots: the two smallest IDs win.
    EXPECT_EQ(ids_of(index.search({0.f}, 2)), (std::vector<VectorId>{4, 7}));
}

TEST(ExactSearch, IdenticalVectorsOrderedById) {
    ExactIndex index(3);
    for (VectorId id : {5u, 3u, 8u, 1u}) index.insert(id, {1.f, 2.f, 3.f});
    EXPECT_EQ(ids_of(index.search({1.f, 2.f, 3.f}, 4)),
              (std::vector<VectorId>{1, 3, 5, 8}));
}

// ---------- k handling ----------

TEST(ExactSearch, KZeroReturnsNothing) {
    ExactIndex index = make_line_index();
    EXPECT_TRUE(index.search({0.f}, 0).empty());
}

TEST(ExactSearch, KLargerThanSizeReturnsAllRanked) {
    ExactIndex index = make_line_index();
    EXPECT_EQ(ids_of(index.search({0.f}, 1000)),
              (std::vector<VectorId>{100, 103, 102, 104, 101}));
}

TEST(ExactSearch, EmptyIndexReturnsNothing) {
    ExactIndex index(4);
    EXPECT_TRUE(index.search({1.f, 2.f, 3.f, 4.f}, 10).empty());
}

// ---------- Other metrics ----------

TEST(ExactSearch, CosineIgnoresMagnitude) {
    ExactIndex index(2, Metric::Cosine);
    index.insert(1, {100.f, 0.f});  // same direction as query, far away
    index.insert(2, {1.f, 1.f});    // 45 degrees off
    index.insert(3, {0.f, 1.f});    // 90 degrees off
    index.insert(4, {-1.f, 0.f});   // opposite
    EXPECT_EQ(ids_of(index.search({1.f, 0.f}, 4)), (std::vector<VectorId>{1, 2, 3, 4}));
}

TEST(ExactSearch, InnerProductPrefersLargerDotProduct) {
    ExactIndex index(2, Metric::InnerProduct);
    index.insert(1, {1.f, 0.f});  // dot with query = 1
    index.insert(2, {3.f, 0.f});  // dot = 3
    index.insert(3, {0.f, 5.f});  // dot = 0
    auto results = index.search({1.f, 0.f}, 3);
    EXPECT_EQ(ids_of(results), (std::vector<VectorId>{2, 1, 3}));
    EXPECT_FLOAT_EQ(results[0].distance, -3.f);  // negated so smaller = closer
}

// ---------- Query validation ----------

TEST(ExactSearch, WrongQueryDimensionThrows) {
    ExactIndex index = make_line_index();
    EXPECT_THROW(index.search({1.f, 2.f}, 1), std::invalid_argument);
    EXPECT_THROW(index.search({}, 1), std::invalid_argument);
}

TEST(ExactSearch, NonFiniteQueryThrows) {
    ExactIndex index = make_line_index();
    EXPECT_THROW(index.search({std::numeric_limits<float>::quiet_NaN()}, 1),
                 std::invalid_argument);
    EXPECT_THROW(index.search({std::numeric_limits<float>::infinity()}, 1),
                 std::invalid_argument);
}

TEST(ExactSearch, ZeroQueryThrowsUnderCosine) {
    ExactIndex index(2, Metric::Cosine);
    index.insert(1, {1.f, 0.f});
    EXPECT_THROW(index.search({0.f, 0.f}, 1), std::invalid_argument);
}

TEST(ExactSearch, ZeroVectorRejectedOnInsertUnderCosine) {
    ExactIndex index(2, Metric::Cosine);
    EXPECT_THROW(index.insert(1, {0.f, 0.f}), std::invalid_argument);
    EXPECT_EQ(index.size(), 0u);
}

TEST(ExactSearch, ZeroVectorsAreFineUnderL2) {
    ExactIndex index(2);
    index.insert(1, {0.f, 0.f});
    EXPECT_EQ(ids_of(index.search({0.f, 0.f}, 1)), (std::vector<VectorId>{1}));
}

// ---------- Randomized cross-check ----------

// Compares search() against an independent, deliberately naive oracle:
// compute every distance by hand, fully sort, take the first k.
TEST(ExactSearch, MatchesNaiveOracleOnRandomData) {
    constexpr std::size_t kDim = 16, kCount = 500;
    std::mt19937 rng(12345);
    // Few distinct values -> many exact distance ties, stressing the tie-break.
    vecdb::PortableUniformInt<int> coord(-3, 3);

    ExactIndex index(kDim);
    std::vector<std::pair<VectorId, Vector>> stored;
    for (std::size_t n = 0; n < kCount; ++n) {
        Vector v(kDim);
        for (auto& x : v) x = static_cast<float>(coord(rng));
        const VectorId id = (n * 7919) % 100'003;  // scrambled, non-sequential IDs
        index.insert(id, v);
        stored.emplace_back(id, v);
    }

    for (int trial = 0; trial < 20; ++trial) {
        Vector q(kDim);
        for (auto& x : q) x = static_cast<float>(coord(rng));

        std::vector<SearchResult> expected;
        for (const auto& [id, v] : stored) {
            double sum = 0;
            for (std::size_t i = 0; i < kDim; ++i) sum += (double(v[i]) - q[i]) * (v[i] - q[i]);
            expected.push_back({id, static_cast<float>(sum)});
        }
        std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
            return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
        });

        for (std::size_t k : {1u, 10u, 77u, 500u}) {
            auto got = index.search(q, k);
            ASSERT_EQ(got.size(), k);
            for (std::size_t i = 0; i < k; ++i) {
                ASSERT_EQ(got[i], expected[i]) << "trial " << trial << ", k " << k << ", rank " << i;
            }
        }
    }
}

// =============================================================================
// Bounded max-heap top-k (Step 5)
//
// search() keeps only the best k candidates in a max heap whose top() is the
// worst kept candidate. These tests target the places a heap implementation
// can go wrong that a full sort cannot: the k boundary, replacement of the
// heap top on ties, and the reversed extraction order.
// =============================================================================

namespace {

// Reference implementation: score every vector, fully sort by
// (distance asc, id asc), take the first k. Distances come from the same
// library function search() uses, so this isolates the *selection* logic.
std::vector<SearchResult> full_sort_top_k(const std::vector<std::pair<VectorId, Vector>>& data,
                                          Metric metric, const Vector& query, std::size_t k) {
    std::vector<SearchResult> all;
    for (const auto& [id, v] : data) all.push_back({id, distance(metric, query, v)});
    std::sort(all.begin(), all.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
    });
    all.resize(std::min(k, all.size()));
    return all;
}

}  // namespace

// ---------- k relative to N ----------

TEST(HeapTopK, KLessThanNKeepsOnlyBestK) {
    ExactIndex index = make_line_index();  // N = 5
    // From 9: 101->1, 104->4, 102->36, 100->81, 103->121
    auto results = index.search({9.f}, 2);
    EXPECT_EQ(ids_of(results), (std::vector<VectorId>{101, 104}));
}

TEST(HeapTopK, KEqualToNReturnsEveryVectorRanked) {
    ExactIndex index = make_line_index();
    EXPECT_EQ(ids_of(index.search({9.f}, 5)),
              (std::vector<VectorId>{101, 104, 102, 100, 103}));
}

TEST(HeapTopK, KGreaterThanNReturnsNEntries) {
    ExactIndex index = make_line_index();
    auto results = index.search({9.f}, 6);
    EXPECT_EQ(results.size(), 5u);
    EXPECT_EQ(results, index.search({9.f}, 5));  // same as k == N
}

TEST(HeapTopK, KZeroReturnsEmpty) {
    ExactIndex index = make_line_index();
    EXPECT_TRUE(index.search({9.f}, 0).empty());
}

TEST(HeapTopK, KOneReturnsSingleBest) {
    ExactIndex index = make_line_index();
    EXPECT_EQ(ids_of(index.search({-1.5f}, 1)), (std::vector<VectorId>{103}));
}

// ---------- Ties at the heap boundary ----------

TEST(HeapTopK, LaterSmallerIdEvictsTiedWorst) {
    // k = 2. After ids 9 and 8 the heap is full and its top (worst) is id 8
    // at distance 4. Id 3 arrives at the SAME distance with a smaller ID, so
    // it ranks ahead of 8 and must replace it.
    ExactIndex index(1);
    index.insert(9, {1.f});  // distance 1
    index.insert(8, {2.f});  // distance 4
    index.insert(3, {-2.f}); // distance 4, smaller id
    EXPECT_EQ(ids_of(index.search({0.f}, 2)), (std::vector<VectorId>{9, 3}));
}

TEST(HeapTopK, LaterLargerIdDoesNotEvictTiedWorst) {
    // Mirror image: id 3 is already in the heap; id 8 ties with it but has a
    // larger ID, so it ranks after 3 and must be dropped.
    ExactIndex index(1);
    index.insert(9, {1.f});
    index.insert(3, {-2.f});
    index.insert(8, {2.f});
    EXPECT_EQ(ids_of(index.search({0.f}, 2)), (std::vector<VectorId>{9, 3}));
}

TEST(HeapTopK, AllDistancesEqualPicksSmallestIds) {
    // Every vector is at the same distance, so selection is decided purely
    // by the ID tie-break. IDs are inserted in scrambled order.
    ExactIndex index(2);
    for (VectorId id : {42u, 7u, 99u, 13u, 1u, 56u, 23u}) index.insert(id, {3.f, 4.f});
    EXPECT_EQ(ids_of(index.search({0.f, 0.f}, 3)), (std::vector<VectorId>{1, 7, 13}));
}

TEST(HeapTopK, TiedDistancesWithDifferentIdsAreOrderedWithinResult) {
    ExactIndex index(1);
    index.insert(50, {1.f});
    index.insert(40, {-1.f});
    index.insert(30, {5.f});
    index.insert(20, {1.f});
    index.insert(10, {-1.f});
    // Four entries tie at distance 1; they must come out in ascending ID.
    auto results = index.search({0.f}, 4);
    EXPECT_EQ(ids_of(results), (std::vector<VectorId>{10, 20, 40, 50}));
    for (const auto& r : results) EXPECT_FLOAT_EQ(r.distance, 1.f);
}

TEST(HeapTopK, ResultDoesNotDependOnInsertionOrder) {
    std::vector<std::pair<VectorId, Vector>> data = {
        {5, {1.f, 1.f}}, {2, {-1.f, 1.f}}, {9, {1.f, -1.f}},
        {4, {2.f, 0.f}}, {7, {0.f, 2.f}},  {1, {0.f, 0.f}}};
    ExactIndex forward(2), backward(2);
    for (const auto& [id, v] : data) forward.insert(id, v);
    for (auto it = data.rbegin(); it != data.rend(); ++it) backward.insert(it->first, it->second);

    for (std::size_t k = 0; k <= data.size(); ++k) {
        EXPECT_EQ(forward.search({0.f, 0.f}, k), backward.search({0.f, 0.f}, k)) << "k " << k;
    }
}

// ---------- Exact equivalence with full-sort search ----------

// For every k from 0 to N + 2 and every metric, the heap result must be
// element-for-element identical (IDs AND distances) to the full-sort
// reference. Coordinates come from {-2..2}, so exact distance ties are very
// common and the tie-break is exercised at almost every k boundary.
TEST(HeapTopK, MatchesFullSortForEveryKAndMetric) {
    constexpr std::size_t kDim = 4, kCount = 60;
    std::mt19937 rng(2026);
    vecdb::PortableUniformInt<int> coord(-2, 2);
    auto random_vector = [&] {
        Vector v(kDim);
        for (auto& x : v) x = static_cast<float>(coord(rng));
        return v;
    };

    for (Metric metric : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        ExactIndex index(kDim, metric);
        std::vector<std::pair<VectorId, Vector>> data;
        while (data.size() < kCount) {
            Vector v = random_vector();
            if (metric == Metric::Cosine && norm(v) == 0.f) continue;  // invalid for cosine
            const VectorId id = (data.size() * 37 + 11) % 1000;      // scrambled IDs
            index.insert(id, v);
            data.emplace_back(id, v);
        }

        for (int trial = 0; trial < 10; ++trial) {
            Vector q = random_vector();
            if (metric == Metric::Cosine && norm(q) == 0.f) continue;
            for (std::size_t k = 0; k <= kCount + 2; ++k) {
                ASSERT_EQ(index.search(q, k), full_sort_top_k(data, metric, q, k))
                    << "metric " << static_cast<int>(metric) << ", trial " << trial
                    << ", k " << k;
            }
        }
    }
}

// Larger dataset, realistic k values, continuous random coordinates.
TEST(HeapTopK, MatchesFullSortOnLargerData) {
    constexpr std::size_t kDim = 32, kCount = 3000;
    std::mt19937 rng(7);
    vecdb::PortableNormal<float> coord(0.f, 1.f);

    ExactIndex index(kDim);
    std::vector<std::pair<VectorId, Vector>> data;
    for (std::size_t n = 0; n < kCount; ++n) {
        Vector v(kDim);
        for (auto& x : v) x = coord(rng);
        index.insert(n * 13 + 5, v);
        data.emplace_back(n * 13 + 5, v);
    }
    for (int trial = 0; trial < 5; ++trial) {
        Vector q(kDim);
        for (auto& x : q) x = coord(rng);
        for (std::size_t k : {1u, 5u, 10u, 100u, 2999u, 3000u}) {
            ASSERT_EQ(index.search(q, k), full_sort_top_k(data, Metric::L2, q, k))
                << "trial " << trial << ", k " << k;
        }
    }
}

// ---------- search_full_sort() baseline ----------

TEST(FullSortBaseline, IdenticalToHeapSearch) {
    std::mt19937 rng(31337);
    vecdb::PortableUniformInt<int> coord(-2, 2);  // frequent ties
    for (Metric metric : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        ExactIndex index(6, metric);
        for (VectorId id = 0; index.size() < 150; ++id) {
            Vector v(6);
            for (auto& x : v) x = static_cast<float>(coord(rng));
            if (metric == Metric::Cosine && norm(v) == 0.f) continue;
            index.insert(id * 101 % 997, v);
        }
        for (int trial = 0; trial < 10; ++trial) {
            Vector q(6);
            do {
                for (auto& x : q) x = static_cast<float>(coord(rng));
            } while (metric == Metric::Cosine && norm(q) == 0.f);
            for (std::size_t k : {0u, 1u, 7u, 149u, 150u, 151u}) {
                ASSERT_EQ(index.search(q, k), index.search_full_sort(q, k))
                    << "metric " << static_cast<int>(metric) << ", k " << k;
            }
        }
    }
}

TEST(FullSortBaseline, ValidatesLikeSearch) {
    ExactIndex index(2, Metric::Cosine);
    EXPECT_TRUE(index.search_full_sort({1.f, 0.f}, 5).empty());
    EXPECT_THROW(index.search_full_sort({1.f}, 1), std::invalid_argument);
    EXPECT_THROW(index.search_full_sort({0.f, 0.f}, 1), std::invalid_argument);
}
