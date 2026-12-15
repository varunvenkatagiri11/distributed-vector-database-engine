// Edge-case suite for ExactIndex, grouped by the checklist it verifies.
// Many basics live in test_exact_index.cpp / test_exact_search.cpp; this file
// adds the corner cases those do not reach. The whole suite is also run under
// AddressSanitizer + UndefinedBehaviorSanitizer (see VECDB_SANITIZE in
// CMakeLists.txt), so out-of-bounds reads, use-after-free, signed overflow,
// etc. anywhere in these paths fail the run.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "vecdb/distance.h"
#include "vecdb/exact_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr Metric kAllMetrics[] = {Metric::L2, Metric::InnerProduct, Metric::Cosine};

std::vector<VectorId> ids_of(const std::vector<SearchResult>& results) {
    std::vector<VectorId> ids;
    for (const auto& r : results) ids.push_back(r.id);
    return ids;
}

}  // namespace

// ============================================================================
// 1. Duplicate IDs and incorrect dimensions
// ============================================================================

TEST(EdgeDuplicates, ExtremeIdsCannotBeInsertedTwice) {
    ExactIndex index(1);
    index.insert(0, {1.f});
    index.insert(std::numeric_limits<VectorId>::max(), {2.f});
    EXPECT_THROW(index.insert(0, {3.f}), std::invalid_argument);
    EXPECT_THROW(index.insert(std::numeric_limits<VectorId>::max(), {3.f}),
                 std::invalid_argument);
    EXPECT_EQ(index.size(), 2u);
}

TEST(EdgeDuplicates, DuplicateDetectedAfterManyInserts) {
    // Duplicate detection must survive hash-map rehashes and buffer growth.
    ExactIndex index(2);
    for (VectorId id = 0; id < 2000; ++id) index.insert(id, {1.f, 2.f});
    for (VectorId id : {0u, 999u, 1999u}) {
        EXPECT_THROW(index.insert(id, {0.f, 0.f}), std::invalid_argument) << id;
    }
    EXPECT_EQ(index.size(), 2000u);
}

TEST(EdgeDuplicates, DuplicateWithWrongDimensionIsRejected) {
    // Both rules are violated; either way the insert must fail cleanly.
    ExactIndex index(2);
    index.insert(1, {1.f, 2.f});
    EXPECT_THROW(index.insert(1, {1.f, 2.f, 3.f}), std::invalid_argument);
    EXPECT_EQ(index.size(), 1u);
}

TEST(EdgeDuplicates, RejectedInsertDoesNotReserveTheId) {
    // An insert that fails validation must not leave the ID "taken".
    ExactIndex index(2);
    EXPECT_THROW(index.insert(7, {1.f}), std::invalid_argument);         // bad dim
    EXPECT_THROW(index.insert(7, {kNaN, 1.f}), std::invalid_argument);   // NaN
    EXPECT_NO_THROW(index.insert(7, {1.f, 2.f}));
    EXPECT_EQ(index.size(), 1u);
}

TEST(EdgeDimensions, LargeDimensionWorks) {
    constexpr std::size_t kDim = 4096;
    ExactIndex index(kDim);
    index.insert(1, Vector(kDim, 0.5f));
    index.insert(2, Vector(kDim, -0.5f));
    auto results = index.search(Vector(kDim, 0.5f), 2);
    EXPECT_EQ(ids_of(results), (std::vector<VectorId>{1, 2}));
    EXPECT_FLOAT_EQ(results[1].distance, static_cast<float>(kDim));  // 4096 * 1^2
}

TEST(EdgeDimensions, OffByOneDimensionsRejectedForInsertAndSearch) {
    ExactIndex index(3);
    index.insert(1, {1.f, 2.f, 3.f});
    EXPECT_THROW(index.insert(2, Vector(2, 1.f)), std::invalid_argument);
    EXPECT_THROW(index.insert(2, Vector(4, 1.f)), std::invalid_argument);
    EXPECT_THROW(index.search(Vector(2, 1.f), 1), std::invalid_argument);
    EXPECT_THROW(index.search(Vector(4, 1.f), 1), std::invalid_argument);
}

// ============================================================================
// 2. Empty database searches
// ============================================================================

TEST(EdgeEmpty, EveryMetricReturnsNothingForAnyK) {
    for (Metric m : kAllMetrics) {
        ExactIndex index(3, m);
        for (std::size_t k : {std::size_t{0}, std::size_t{1}, std::size_t{100},
                              std::numeric_limits<std::size_t>::max()}) {
            EXPECT_TRUE(index.search({1.f, 2.f, 3.f}, k).empty())
                << "metric " << static_cast<int>(m) << ", k " << k;
        }
    }
}

TEST(EdgeEmpty, InvalidQueryStillRejectedOnEmptyIndex) {
    // An empty index must not skip validation: a bad query is a caller bug
    // whether or not there happens to be data yet.
    ExactIndex index(3, Metric::Cosine);
    EXPECT_THROW(index.search({1.f, 2.f}, 5), std::invalid_argument);
    EXPECT_THROW(index.search({kNaN, 0.f, 0.f}, 5), std::invalid_argument);
    EXPECT_THROW(index.search({0.f, 0.f, 0.f}, 5), std::invalid_argument);
}

TEST(EdgeEmpty, IndexStaysEmptyAfterOnlyFailedInserts) {
    ExactIndex index(2);
    EXPECT_THROW(index.insert(1, {kInf, 0.f}), std::invalid_argument);
    EXPECT_TRUE(index.search({0.f, 0.f}, 10).empty());
}

// ============================================================================
// 3. NaN and infinity
// ============================================================================

TEST(EdgeNonFinite, RejectedInEveryPosition) {
    // The finiteness check must scan the whole vector, not stop early.
    constexpr std::size_t kDim = 5;
    for (float bad : {kNaN, kInf, -kInf}) {
        for (std::size_t pos = 0; pos < kDim; ++pos) {
            ExactIndex index(kDim);
            Vector v(kDim, 1.f);
            v[pos] = bad;
            EXPECT_THROW(index.insert(1, v), std::invalid_argument) << "insert pos " << pos;
            index.insert(2, Vector(kDim, 1.f));
            EXPECT_THROW(index.search(v, 1), std::invalid_argument) << "search pos " << pos;
        }
    }
}

TEST(EdgeNonFinite, SignalingNaNRejected) {
    ExactIndex index(2);
    const float snan = std::numeric_limits<float>::signaling_NaN();
    EXPECT_THROW(index.insert(1, {snan, 0.f}), std::invalid_argument);
}

TEST(EdgeNonFinite, HugeFiniteValuesNeverProduceNaNDistances) {
    // max float squared overflows float, but distances are accumulated in
    // double and the result is at worst +inf, never NaN, so ranking still
    // works and the tie-break is still well defined.
    const float big = std::numeric_limits<float>::max();
    ExactIndex index(2);
    index.insert(1, {big, big});
    index.insert(2, {-big, -big});
    index.insert(3, {0.f, 0.f});
    auto results = index.search({big, big}, 3);
    ASSERT_EQ(results.size(), 3u);
    for (const auto& r : results) EXPECT_FALSE(std::isnan(r.distance)) << r.id;
    EXPECT_EQ(results[0].id, 1u);  // exact match, distance 0
    EXPECT_EQ(results[0].distance, 0.f);
}

// ============================================================================
// 4. Zero vectors with cosine distance
// ============================================================================

TEST(EdgeCosineZero, NegativeZeroIsStillZero) {
    ExactIndex index(2, Metric::Cosine);
    EXPECT_THROW(index.insert(1, {-0.f, 0.f}), std::invalid_argument);
    EXPECT_THROW(index.insert(1, {-0.f, -0.f}), std::invalid_argument);
}

TEST(EdgeCosineZero, TinyNonZeroVectorIsAccepted) {
    // The smallest positive float is a valid direction. Its squared norm
    // underflows to 0 in float, but the norm is computed in double, so it
    // must not be mistaken for a zero vector.
    const float tiny = std::numeric_limits<float>::denorm_min();
    ExactIndex index(2, Metric::Cosine);
    EXPECT_NO_THROW(index.insert(1, {tiny, 0.f}));
    index.insert(2, {0.f, 1.f});
    auto results = index.search({1.f, 0.f}, 2);
    EXPECT_EQ(ids_of(results), (std::vector<VectorId>{1, 2}));
    EXPECT_NEAR(results[0].distance, 0.f, 1e-6f);
}

TEST(EdgeCosineZero, ZeroVectorsAllowedUnderOtherMetrics) {
    for (Metric m : {Metric::L2, Metric::InnerProduct}) {
        ExactIndex index(2, m);
        EXPECT_NO_THROW(index.insert(1, {0.f, 0.f})) << static_cast<int>(m);
        EXPECT_NO_THROW(index.search({0.f, 0.f}, 1)) << static_cast<int>(m);
    }
}

TEST(EdgeCosineZero, DistanceFunctionRejectsZeroOnEitherSide) {
    EXPECT_THROW(cosine_distance({0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}), std::invalid_argument);
    EXPECT_THROW(cosine_distance({1.f, 0.f, 0.f}, {0.f, 0.f, 0.f}), std::invalid_argument);
}

// ============================================================================
// 5. Equal-distance tie-breaking (smaller ID wins)
// ============================================================================

TEST(EdgeTies, ExtremeIdsTieBreakCorrectly) {
    ExactIndex index(1);
    index.insert(std::numeric_limits<VectorId>::max(), {1.f});
    index.insert(0, {-1.f});
    index.insert(1ULL << 63, {1.f});
    EXPECT_EQ(ids_of(index.search({0.f}, 3)),
              (std::vector<VectorId>{0, 1ULL << 63, std::numeric_limits<VectorId>::max()}));
}

TEST(EdgeTies, TiesUnderEveryMetric) {
    for (Metric m : kAllMetrics) {
        ExactIndex index(2, m);
        // Same vector under three IDs, inserted out of order: always tied.
        for (VectorId id : {8u, 2u, 5u}) index.insert(id, {1.f, 1.f});
        index.insert(1, {-1.f, -1.f});  // strictly worse under every metric
        EXPECT_EQ(ids_of(index.search({1.f, 1.f}, 2)), (std::vector<VectorId>{2, 5}))
            << "metric " << static_cast<int>(m);
    }
}

TEST(EdgeTies, LargeTieGroupStraddlingK) {
    // 100 vectors at an identical distance, k cuts through the middle: the
    // k smallest IDs must win regardless of insertion order.
    ExactIndex index(1);
    std::vector<VectorId> ids(100);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = i * 10;
    vecdb::portable_shuffle(ids.begin(), ids.end(), std::mt19937(99));
    for (VectorId id : ids) index.insert(id, {(id % 20 == 0) ? 1.f : -1.f});  // all dist 1
    auto results = index.search({0.f}, 37);
    ASSERT_EQ(results.size(), 37u);
    for (std::size_t i = 0; i < results.size(); ++i) EXPECT_EQ(results[i].id, i * 10);
}

// ============================================================================
// 6. Requesting more results than are available
// ============================================================================

TEST(EdgeOversizedK, MaxSizeKReturnsEverythingWithoutOverflow) {
    // k = SIZE_MAX must be capped before anything is sized from it; reserving
    // k slots directly would throw std::length_error or allocate wildly.
    ExactIndex index(1);
    for (VectorId id = 0; id < 10; ++id) index.insert(id, {static_cast<float>(id)});
    auto results = index.search({0.f}, std::numeric_limits<std::size_t>::max());
    ASSERT_EQ(results.size(), 10u);
    for (std::size_t i = 0; i < 10; ++i) EXPECT_EQ(results[i].id, i);
}

TEST(EdgeOversizedK, EveryKAboveSizeGivesTheSameFullRanking) {
    ExactIndex index(2);
    index.insert(3, {1.f, 0.f});
    index.insert(1, {0.f, 2.f});
    index.insert(2, {3.f, 3.f});
    const auto full = index.search({0.f, 0.f}, 3);
    for (std::size_t k : {4u, 5u, 1000u}) EXPECT_EQ(index.search({0.f, 0.f}, k), full) << k;
}

TEST(EdgeOversizedK, SingleVectorIndex) {
    ExactIndex index(2);
    index.insert(42, {1.f, 1.f});
    EXPECT_EQ(ids_of(index.search({0.f, 0.f}, 1)), (std::vector<VectorId>{42}));
    EXPECT_EQ(ids_of(index.search({0.f, 0.f}, 50)), (std::vector<VectorId>{42}));
}

// ============================================================================
// 7. Heap results match the original sorting implementation
// ============================================================================

namespace {

// A faithful copy of search() as it was BEFORE the max-heap change (Step 4):
// score every vector into an O(n) array, std::partial_sort the best k to the
// front, truncate. Kept here purely as a regression oracle.
std::vector<SearchResult> original_partial_sort_search(
    const std::vector<std::pair<VectorId, Vector>>& data, Metric metric,
    const Vector& query, std::size_t k) {
    const std::size_t n = data.size();
    if (k == 0 || n == 0) return {};
    k = std::min(k, n);
    std::vector<SearchResult> candidates;
    candidates.reserve(n);
    for (const auto& [id, v] : data) candidates.push_back({id, distance(metric, query, v)});
    std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(),
                      [](const SearchResult& a, const SearchResult& b) {
                          if (a.distance != b.distance) return a.distance < b.distance;
                          return a.id < b.id;
                      });
    candidates.resize(k);
    return candidates;
}

}  // namespace

TEST(EdgeHeapVsSort, MatchesOriginalPartialSortImplementation) {
    std::mt19937 rng(424242);
    for (Metric metric : kAllMetrics) {
        for (std::size_t dim : {1u, 3u, 17u}) {
            // Coarse integer coordinates -> frequent exact ties.
            vecdb::PortableUniformInt<int> coord(-3, 3);
            auto random_vector = [&] {
                Vector v(dim);
                do {
                    for (auto& x : v) x = static_cast<float>(coord(rng));
                } while (metric == Metric::Cosine && norm(v) == 0.f);
                return v;
            };

            ExactIndex index(dim, metric);
            std::vector<std::pair<VectorId, Vector>> data;
            vecdb::PortableUniformInt<VectorId> id_dist(0, 1'000'000);
            while (data.size() < 200) {
                const VectorId id = id_dist(rng);
                if (index.contains(id)) continue;  // keep IDs unique
                Vector v = random_vector();
                index.insert(id, v);
                data.emplace_back(id, v);
            }

            for (int trial = 0; trial < 5; ++trial) {
                const Vector q = random_vector();
                for (std::size_t k : {0u, 1u, 2u, 10u, 50u, 199u, 200u, 201u, 1000u}) {
                    ASSERT_EQ(index.search(q, k),
                              original_partial_sort_search(data, metric, q, k))
                        << "metric " << static_cast<int>(metric) << ", dim " << dim
                        << ", trial " << trial << ", k " << k;
                }
            }
        }
    }
}
