#pragma once

#include "vecdb/types.h"

namespace vecdb {

float l2_squared(const float* a, const float* b, std::size_t dim);
float inner_product(const float* a, const float* b, std::size_t dim);
float distance(Metric metric, const float* a, const float* b, std::size_t dim);

}  // namespace vecdb
