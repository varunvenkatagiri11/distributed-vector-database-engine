#include <gtest/gtest.h>

#include <stdexcept>

#include "vecdb/hnsw_index.h"

using namespace vecdb;

class HnswIndexTest : public ::testing::Test {
protected:
    HnswIndex index{{.dim = 2}};

    void SetUp() override {
        index.insert(1, {0.f, 0.f});
        index.insert(2, {1.f, 1.f});
        index.insert(3, {10.f, 10.f});
    }
};

TEST_F(HnswIndexTest, SizeReflectsInserts) { EXPECT_EQ(index.size(), 3u); }

TEST_F(HnswIndexTest, SearchReturnsNearestInOrder) {
    auto hits = index.search({0.9f, 0.9f}, 2);
    ASSERT_EQ(hits.size(), 2u);
    EXPECT_EQ(hits[0].id, 2u);
    EXPECT_EQ(hits[1].id, 1u);
}

TEST_F(HnswIndexTest, KLargerThanSizeReturnsAll) {
    EXPECT_EQ(index.search({0.f, 0.f}, 100).size(), 3u);
}

TEST_F(HnswIndexTest, RemoveExcludesFromResults) {
    EXPECT_TRUE(index.remove(2));
    EXPECT_FALSE(index.remove(2));
    EXPECT_EQ(index.search({0.9f, 0.9f}, 1)[0].id, 1u);
}

TEST_F(HnswIndexTest, DimensionMismatchThrows) {
    EXPECT_THROW(index.insert(4, {1.f, 2.f, 3.f}), std::invalid_argument);
    EXPECT_THROW(index.search({1.f}, 1), std::invalid_argument);
}

TEST(HnswIndexCosine, RejectsZeroVector) {
    HnswIndex index({.dim = 2, .metric = Metric::Cosine});
    EXPECT_THROW(index.insert(1, {0.f, 0.f}), std::invalid_argument);
    EXPECT_NO_THROW(index.insert(2, {1.f, 0.f}));
}
