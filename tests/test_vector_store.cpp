// Tests for VectorStore, the storage shared by ExactIndex and HNSWIndex.
// Validation rules are tested in depth through ExactIndex (test_exact_index,
// test_edge_cases); this file covers what VectorStore adds on its own: rows,
// the ID <-> row mapping, views and row-based distances.
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "vecdb/distance.h"
#include "vecdb/vector_store.h"

using namespace vecdb;

TEST(VectorStore, RowsAreAssignedInInsertionOrder) {
    VectorStore store(2, Metric::L2);
    EXPECT_EQ(store.insert(500, {1.f, 2.f}), 0u);
    EXPECT_EQ(store.insert(7, {3.f, 4.f}), 1u);
    EXPECT_EQ(store.insert(123, {5.f, 6.f}), 2u);
    EXPECT_EQ(store.size(), 3u);
}

TEST(VectorStore, MapsIdsToRowsAndBack) {
    VectorStore store(1, Metric::L2);
    store.insert(500, {1.f});
    store.insert(7, {2.f});
    EXPECT_EQ(store.row_of(7), 1u);
    EXPECT_EQ(store.id_at(0), 500u);
    EXPECT_EQ(store.id_at(1), 7u);
    EXPECT_FALSE(store.row_of(999).has_value());
}

TEST(VectorStore, ViewReadsStoredValues) {
    VectorStore store(3, Metric::L2);
    store.insert(1, {1.f, 2.f, 3.f});
    store.insert(2, {4.f, 5.f, 6.f});
    auto v = store.view(1);
    ASSERT_EQ(v.size(), 3u);
    EXPECT_FLOAT_EQ(v[0], 4.f);
    EXPECT_FLOAT_EQ(v[2], 6.f);
    EXPECT_EQ(store.view(0).data() + 3, store.view(1).data());  // contiguous rows
}

TEST(VectorStore, RowDistancesUseTheMetric) {
    VectorStore l2(2, Metric::L2), cos(2, Metric::Cosine);
    for (VectorStore* s : {&l2, &cos}) {
        s->insert(1, {1.f, 0.f});
        s->insert(2, {0.f, 3.f});
    }
    EXPECT_FLOAT_EQ(l2.distance(0, 1), 10.f);
    EXPECT_NEAR(cos.distance(0, 1), 1.f, 1e-6f);
    EXPECT_FLOAT_EQ(l2.distance(Vector{1.f, 1.f}, 0), 1.f);
}

TEST(VectorStore, ErrorMessagesNameTheCaller) {
    VectorStore store(2, Metric::L2);
    try {
        store.insert(1, {1.f}, "MyIndex::insert");
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("MyIndex::insert"), std::string::npos) << e.what();
    }
}

TEST(VectorStore, RejectsBadInputLikeExactIndex) {
    EXPECT_THROW(VectorStore(0, Metric::L2), std::invalid_argument);
    VectorStore store(2, Metric::Cosine);
    store.insert(1, {1.f, 0.f});
    EXPECT_THROW(store.insert(1, {0.f, 1.f}), std::invalid_argument);  // duplicate
    EXPECT_THROW(store.insert(2, {0.f, 0.f}), std::invalid_argument);  // cosine zero
    EXPECT_THROW(store.get(42), std::out_of_range);
    EXPECT_EQ(store.size(), 1u);
}
