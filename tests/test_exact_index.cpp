// =============================================================================
// test_exact_index.cpp: unit tests for ExactIndex storage and insert()
// =============================================================================
//
// PURPOSE
//   Checks that ExactIndex stores vectors correctly before any searching is
//   involved: size() growth, copies of the caller's data, contiguous rows,
//   arbitrary 64-bit IDs (0 and UINT64_MAX), thousands of inserts across
//   buffer resizes, and that rejected inserts (wrong dimension, duplicate ID,
//   NaN or infinity) throw AND leave the index exactly as it was.
//   Search behavior is tested in test_exact_search.cpp.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "vecdb/exact_index.h"

using namespace vecdb;

namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

// Compares a stored view element-by-element against the expected vector.
void expect_vector_eq(std::span<const float> actual, const Vector& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[i], expected[i]) << "component " << i;
    }
}
}  // namespace

// ---------- Construction ----------

TEST(ExactIndex, StartsEmpty) {
    ExactIndex index(4);
    EXPECT_EQ(index.size(), 0u);
    EXPECT_EQ(index.dim(), 4u);
    EXPECT_FALSE(index.contains(0));
}

TEST(ExactIndex, ZeroDimensionThrows) {
    EXPECT_THROW(ExactIndex(0), std::invalid_argument);
}

// ---------- insert() and size() ----------

TEST(ExactIndex, InsertIncreasesSize) {
    ExactIndex index(2);
    index.insert(10, {1.f, 2.f});
    EXPECT_EQ(index.size(), 1u);
    index.insert(20, {3.f, 4.f});
    EXPECT_EQ(index.size(), 2u);
}

TEST(ExactIndex, StoresCopyOfValues) {
    ExactIndex index(3);
    Vector v{1.f, -2.5f, 3.25f};
    index.insert(7, v);
    v[0] = 999.f;  // mutating the caller's vector must not affect the index
    expect_vector_eq(index.get(7), {1.f, -2.5f, 3.25f});
}

TEST(ExactIndex, SparseAndExtremeIdsAreSupported) {
    ExactIndex index(1);
    index.insert(0, {1.f});
    index.insert(std::numeric_limits<std::uint64_t>::max(), {2.f});
    index.insert(123'456'789'012ULL, {3.f});
    EXPECT_EQ(index.size(), 3u);
    expect_vector_eq(index.get(std::numeric_limits<std::uint64_t>::max()), {2.f});
}

TEST(ExactIndex, ManyInsertsKeepEveryVectorIntact) {
    // Crosses many buffer reallocations; every row must still map correctly.
    constexpr std::size_t kDim = 8, kCount = 5000;
    ExactIndex index(kDim);
    for (std::size_t n = 0; n < kCount; ++n) {
        Vector v(kDim);
        for (std::size_t i = 0; i < kDim; ++i) v[i] = static_cast<float>(n * kDim + i);
        index.insert(n * 3 + 1, v);  // non-dense IDs
    }
    ASSERT_EQ(index.size(), kCount);
    for (std::size_t n = 0; n < kCount; n += 499) {
        auto stored = index.get(n * 3 + 1);
        EXPECT_FLOAT_EQ(stored[0], static_cast<float>(n * kDim));
        EXPECT_FLOAT_EQ(stored[kDim - 1], static_cast<float>(n * kDim + kDim - 1));
    }
}

TEST(ExactIndex, VectorsAreStoredContiguously) {
    ExactIndex index(3);
    index.insert(1, {1.f, 2.f, 3.f});
    index.insert(2, {4.f, 5.f, 6.f});
    // Row 1 must begin exactly where row 0 ends in the shared buffer.
    EXPECT_EQ(index.get(1).data() + 3, index.get(2).data());
}

// ---------- Validation: dimensions ----------

TEST(ExactIndex, WrongDimensionThrows) {
    ExactIndex index(3);
    EXPECT_THROW(index.insert(1, {1.f, 2.f}), std::invalid_argument);
    EXPECT_THROW(index.insert(1, {1.f, 2.f, 3.f, 4.f}), std::invalid_argument);
    EXPECT_THROW(index.insert(1, {}), std::invalid_argument);
}

// ---------- Validation: duplicate IDs ----------

TEST(ExactIndex, DuplicateIdThrows) {
    ExactIndex index(2);
    index.insert(5, {1.f, 2.f});
    EXPECT_THROW(index.insert(5, {3.f, 4.f}), std::invalid_argument);
}

TEST(ExactIndex, DuplicateIdKeepsOriginalVector) {
    ExactIndex index(2);
    index.insert(5, {1.f, 2.f});
    EXPECT_THROW(index.insert(5, {3.f, 4.f}), std::invalid_argument);
    expect_vector_eq(index.get(5), {1.f, 2.f});
}

// ---------- Validation: non-finite values ----------

TEST(ExactIndex, NaNThrows) {
    ExactIndex index(3);
    EXPECT_THROW(index.insert(1, {1.f, kNaN, 3.f}), std::invalid_argument);
}

TEST(ExactIndex, InfinityThrows) {
    ExactIndex index(2);
    EXPECT_THROW(index.insert(1, {kInf, 0.f}), std::invalid_argument);
    EXPECT_THROW(index.insert(2, {0.f, -kInf}), std::invalid_argument);
}

TEST(ExactIndex, ExtremeFiniteValuesAreAccepted) {
    ExactIndex index(3);
    const float max = std::numeric_limits<float>::max();
    const float tiny = std::numeric_limits<float>::denorm_min();
    EXPECT_NO_THROW(index.insert(1, {max, -max, tiny}));
}

// ---------- Failed inserts leave the index unchanged ----------

TEST(ExactIndex, RejectedInsertLeavesIndexUnchanged) {
    ExactIndex index(2);
    index.insert(1, {1.f, 2.f});

    EXPECT_THROW(index.insert(2, {1.f}), std::invalid_argument);       // bad dim
    EXPECT_THROW(index.insert(1, {9.f, 9.f}), std::invalid_argument);  // duplicate
    EXPECT_THROW(index.insert(3, {kNaN, 0.f}), std::invalid_argument); // NaN

    EXPECT_EQ(index.size(), 1u);
    EXPECT_FALSE(index.contains(2));
    EXPECT_FALSE(index.contains(3));

    // A valid insert afterwards must land in the next row as normal.
    index.insert(2, {3.f, 4.f});
    EXPECT_EQ(index.size(), 2u);
    EXPECT_EQ(index.get(1).data() + 2, index.get(2).data());
}

// ---------- get() ----------

TEST(ExactIndex, GetUnknownIdThrows) {
    ExactIndex index(2);
    EXPECT_THROW(index.get(42), std::out_of_range);
}
