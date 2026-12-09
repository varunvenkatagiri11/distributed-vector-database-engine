#pragma once

#include "vecdb/types.h"

namespace vecdb {

// All functions take the vectors by const reference: no copies are made and
// the inputs are guaranteed not to be modified.
//
// Every function throws std::invalid_argument if the vectors are empty or
// have different dimensions.

// Squared Euclidean distance: sum((a[i] - b[i])^2).
// The square root is skipped because it does not change nearest-neighbor
// ordering and is comparatively expensive.
float l2_squared(const Vector& a, const Vector& b);

// Dot product: sum(a[i] * b[i]).
float inner_product(const Vector& a, const Vector& b);

// Cosine distance: 1 - cos(angle between a and b), in the range [0, 2].
// 0 = same direction, 1 = orthogonal, 2 = opposite direction.
// Throws std::invalid_argument if either vector has zero length, because the
// angle to a zero vector is undefined.
float cosine_distance(const Vector& a, const Vector& b);

// Distance under the given metric; smaller always means "more similar".
// For InnerProduct this returns the negated dot product.
float distance(Metric metric, const Vector& a, const Vector& b);

// Euclidean length (L2 norm) of v. Throws std::invalid_argument if v is empty.
float norm(const Vector& v);

}  // namespace vecdb
