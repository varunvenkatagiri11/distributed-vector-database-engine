#include <gtest/gtest.h>

#include "vecdb/distance.h"

using namespace vecdb;

TEST(Distance, L2Squared) {
    const float a[] = {0.f, 0.f}, b[] = {3.f, 4.f};
    EXPECT_FLOAT_EQ(l2_squared(a, b, 2), 25.f);
}

TEST(Distance, InnerProduct) {
    const float a[] = {1.f, 2.f, 3.f}, b[] = {4.f, 5.f, 6.f};
    EXPECT_FLOAT_EQ(inner_product(a, b, 3), 32.f);
}

TEST(Distance, CosineOfParallelVectorsIsZero) {
    const float a[] = {1.f, 1.f}, b[] = {2.f, 2.f};
    EXPECT_NEAR(distance(Metric::Cosine, a, b, 2), 0.f, 1e-6);
}

TEST(Distance, CosineOfOrthogonalVectorsIsOne) {
    const float a[] = {1.f, 0.f}, b[] = {0.f, 1.f};
    EXPECT_NEAR(distance(Metric::Cosine, a, b, 2), 1.f, 1e-6);
}
