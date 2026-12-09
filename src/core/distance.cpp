#include "vecdb/distance.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vecdb {

namespace {

void check_dimensions(const Vector& a, const Vector& b) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument("distance: vectors must not be empty");
    }
    if (a.size() != b.size()) {
        throw std::invalid_argument("distance: dimension mismatch (" +
                                    std::to_string(a.size()) + " vs " +
                                    std::to_string(b.size()) + ")");
    }
}

// Sums are accumulated in double: adding many floats loses precision as the
// running total grows, and the result is only narrowed to float at the end.
double dot(const Vector& a, const Vector& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

}  // namespace

float l2_squared(const Vector& a, const Vector& b) {
    check_dimensions(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        sum += d * d;
    }
    return static_cast<float>(sum);
}

float inner_product(const Vector& a, const Vector& b) {
    check_dimensions(a, b);
    return static_cast<float>(dot(a, b));
}

float norm(const Vector& v) {
    if (v.empty()) throw std::invalid_argument("norm: vector must not be empty");
    return static_cast<float>(std::sqrt(dot(v, v)));
}

float cosine_distance(const Vector& a, const Vector& b) {
    check_dimensions(a, b);
    const double norm_a = std::sqrt(dot(a, a));
    const double norm_b = std::sqrt(dot(b, b));
    if (norm_a == 0.0 || norm_b == 0.0) {
        throw std::invalid_argument("cosine_distance: zero vector has no direction");
    }
    // Rounding can push the similarity slightly outside [-1, 1]
    // (e.g. 1.0000001 for identical vectors), so clamp it.
    const double similarity = std::clamp(dot(a, b) / (norm_a * norm_b), -1.0, 1.0);
    return static_cast<float>(1.0 - similarity);
}

float distance(Metric metric, const Vector& a, const Vector& b) {
    switch (metric) {
        case Metric::L2: return l2_squared(a, b);
        case Metric::InnerProduct: return -inner_product(a, b);
        case Metric::Cosine: return cosine_distance(a, b);
    }
    throw std::invalid_argument("distance: unknown metric");
}

}  // namespace vecdb
