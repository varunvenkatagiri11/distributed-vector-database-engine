#pragma once

#include "vecdb/types.h"

namespace vecdb {

// The core functions take VectorView (std::span<const float>): a read-only
// view that works for an owned Vector *and* for a row inside an index's
// contiguous buffer, with no copy either way. The Vector overloads at the
// bottom exist so callers can pass braced lists like {1.f, 2.f}, which do not
// convert to std::span in C++20.
//
// Every function throws std::invalid_argument if the vectors are empty or
// have different dimensions.

// Squared Euclidean distance: sum((a[i] - b[i])^2).
// The square root is skipped because it does not change nearest-neighbor
// ordering and is comparatively expensive.
float l2_squared(VectorView a, VectorView b);

// Dot product: sum(a[i] * b[i]).
float inner_product(VectorView a, VectorView b);

// Cosine distance: 1 - cos(angle between a and b), in the range [0, 2].
// 0 = same direction, 1 = orthogonal, 2 = opposite direction.
// Throws std::invalid_argument if either vector has zero length, because the
// angle to a zero vector is undefined.
float cosine_distance(VectorView a, VectorView b);

// Distance under the given metric; smaller always means "more similar".
// For InnerProduct this returns the negated dot product.
float distance(Metric metric, VectorView a, VectorView b);

// Euclidean length (L2 norm) of v. Throws std::invalid_argument if v is empty.
float norm(VectorView v);

// ---- Convenience overloads for owned vectors / braced lists ---------------
inline float l2_squared(const Vector& a, const Vector& b) {
    return l2_squared(VectorView(a), VectorView(b));
}
inline float inner_product(const Vector& a, const Vector& b) {
    return inner_product(VectorView(a), VectorView(b));
}
inline float cosine_distance(const Vector& a, const Vector& b) {
    return cosine_distance(VectorView(a), VectorView(b));
}
inline float distance(Metric metric, const Vector& a, const Vector& b) {
    return distance(metric, VectorView(a), VectorView(b));
}
inline float norm(const Vector& v) { return norm(VectorView(v)); }

}  // namespace vecdb
