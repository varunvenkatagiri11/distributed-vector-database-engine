// =============================================================================
// test_distance.cpp: unit tests for the distance functions (distance.h)
// =============================================================================
//
// PURPOSE
//   Every search result depends on these formulas being right, so they are
//   checked against values worked out by hand (3-4-5 triangle, perpendicular
//   and opposite vectors, 45 degrees) and against the mathematical properties
//   a distance must have: zero for identical vectors, symmetry, and (for
//   cosine) ignoring vector length.
//
// ALSO COVERED
//   Input validation: empty vectors, mismatched dimensions and, for cosine,
//   zero vectors (which have no direction) all throw std::invalid_argument.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "vecdb/distance.h"

using namespace vecdb;

// ---------- Squared Euclidean (L2) ----------

TEST(L2Squared, KnownValue) {
    EXPECT_FLOAT_EQ(l2_squared({0.f, 0.f}, {3.f, 4.f}), 25.f);  // 3-4-5 triangle
}

TEST(L2Squared, IdenticalVectorsAreZero) {
    const Vector v{1.5f, -2.f, 7.25f};
    EXPECT_FLOAT_EQ(l2_squared(v, v), 0.f);
}

TEST(L2Squared, IsSymmetric) {
    const Vector a{1.f, 2.f, 3.f}, b{-4.f, 0.5f, 9.f};
    EXPECT_FLOAT_EQ(l2_squared(a, b), l2_squared(b, a));
}

TEST(L2Squared, HandlesNegativeComponents) {
    EXPECT_FLOAT_EQ(l2_squared({-1.f, -1.f}, {1.f, 1.f}), 8.f);
}

TEST(L2Squared, ZeroVectorsAreAllowed) {
    EXPECT_FLOAT_EQ(l2_squared({0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}), 0.f);
    EXPECT_FLOAT_EQ(l2_squared({0.f, 0.f}, {1.f, 2.f}), 5.f);
}

TEST(L2Squared, SingleDimension) {
    EXPECT_FLOAT_EQ(l2_squared({2.f}, {-3.f}), 25.f);
}

TEST(L2Squared, HighDimensional) {
    const Vector a(1536, 1.f), b(1536, 0.f);
    EXPECT_FLOAT_EQ(l2_squared(a, b), 1536.f);
}

TEST(L2Squared, DimensionMismatchThrows) {
    EXPECT_THROW(l2_squared({1.f, 2.f}, {1.f, 2.f, 3.f}), std::invalid_argument);
}

TEST(L2Squared, EmptyVectorThrows) {
    EXPECT_THROW(l2_squared(Vector{}, Vector{}), std::invalid_argument);
    EXPECT_THROW(l2_squared({}, {1.f}), std::invalid_argument);
}

// ---------- Cosine ----------

TEST(CosineDistance, SameDirectionIsZero) {
    EXPECT_NEAR(cosine_distance({1.f, 1.f}, {2.f, 2.f}), 0.f, 1e-6f);
}

TEST(CosineDistance, IdenticalVectorsAreZero) {
    const Vector v{0.3f, -0.7f, 0.1f, 0.9f};
    EXPECT_NEAR(cosine_distance(v, v), 0.f, 1e-6f);
}

TEST(CosineDistance, OrthogonalIsOne) {
    EXPECT_NEAR(cosine_distance({1.f, 0.f}, {0.f, 1.f}), 1.f, 1e-6f);
}

TEST(CosineDistance, OppositeIsTwo) {
    EXPECT_NEAR(cosine_distance({1.f, 2.f}, {-1.f, -2.f}), 2.f, 1e-6f);
}

TEST(CosineDistance, FortyFiveDegrees) {
    EXPECT_NEAR(cosine_distance({1.f, 0.f}, {1.f, 1.f}), 1.f - std::sqrt(0.5f), 1e-6f);
}

TEST(CosineDistance, IgnoresMagnitude) {
    EXPECT_NEAR(cosine_distance({1.f, 2.f, 3.f}, {100.f, 200.f, 300.f}), 0.f, 1e-6f);
}

TEST(CosineDistance, IsSymmetric) {
    const Vector a{1.f, 2.f, 3.f}, b{-4.f, 0.5f, 9.f};
    EXPECT_FLOAT_EQ(cosine_distance(a, b), cosine_distance(b, a));
}

TEST(CosineDistance, NeverLeavesValidRangeDueToRounding) {
    // Values that tend to produce similarity slightly above 1 without clamping.
    const Vector v{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
    const float d = cosine_distance(v, v);
    EXPECT_GE(d, 0.f);
    EXPECT_LE(d, 2.f);
}

TEST(CosineDistance, ZeroVectorThrows) {
    EXPECT_THROW(cosine_distance({0.f, 0.f}, {1.f, 2.f}), std::invalid_argument);
    EXPECT_THROW(cosine_distance({1.f, 2.f}, {0.f, 0.f}), std::invalid_argument);
    EXPECT_THROW(cosine_distance({0.f, 0.f}, {0.f, 0.f}), std::invalid_argument);
}

TEST(CosineDistance, DimensionMismatchThrows) {
    EXPECT_THROW(cosine_distance({1.f}, {1.f, 2.f}), std::invalid_argument);
}

TEST(CosineDistance, EmptyVectorThrows) {
    EXPECT_THROW(cosine_distance(Vector{}, Vector{}), std::invalid_argument);
}

// ---------- Inner product, norm, metric dispatch ----------

TEST(InnerProduct, KnownValue) {
    EXPECT_FLOAT_EQ(inner_product({1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}), 32.f);
}

TEST(InnerProduct, DimensionMismatchThrows) {
    EXPECT_THROW(inner_product({1.f}, {1.f, 2.f}), std::invalid_argument);
}

TEST(Norm, KnownValue) { EXPECT_FLOAT_EQ(norm({3.f, 4.f}), 5.f); }

TEST(Norm, EmptyThrows) { EXPECT_THROW(norm(Vector{}), std::invalid_argument); }

TEST(Distance, DispatchesByMetric) {
    const Vector a{1.f, 0.f}, b{0.f, 1.f};
    EXPECT_FLOAT_EQ(distance(Metric::L2, a, b), 2.f);
    EXPECT_NEAR(distance(Metric::Cosine, a, b), 1.f, 1e-6f);
    EXPECT_FLOAT_EQ(distance(Metric::InnerProduct, {1.f, 2.f}, {3.f, 4.f}), -11.f);
}
