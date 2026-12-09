#include "vecdb/distance.h"

#include <cmath>

namespace vecdb {

float l2_squared(const float* a, const float* b, std::size_t dim) {
    float sum = 0.f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

float inner_product(const float* a, const float* b, std::size_t dim) {
    float sum = 0.f;
    for (std::size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

float distance(Metric metric, const float* a, const float* b, std::size_t dim) {
    switch (metric) {
        case Metric::L2: return l2_squared(a, b, dim);
        case Metric::InnerProduct: return -inner_product(a, b, dim);
        case Metric::Cosine: {
            const float na = std::sqrt(inner_product(a, a, dim));
            const float nb = std::sqrt(inner_product(b, b, dim));
            if (na == 0.f || nb == 0.f) return 1.f;
            return 1.f - inner_product(a, b, dim) / (na * nb);
        }
    }
    return 0.f;
}

}  // namespace vecdb
