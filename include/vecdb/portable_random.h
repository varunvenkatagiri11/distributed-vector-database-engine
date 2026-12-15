// =============================================================================
// portable_random.h: random distributions that give the SAME numbers everywhere
// =============================================================================
//
// PURPOSE
//   Makes "same seed, same result" true across operating systems and
//   compilers, not just on one machine.
//
// WHY THIS EXISTS
//   The C++ standard fixes the exact output of random ENGINES such as
//   std::mt19937 / std::mt19937_64, but NOT of the DISTRIBUTIONS built on
//   them (std::normal_distribution, std::uniform_real_distribution,
//   std::uniform_int_distribution, std::shuffle). libstdc++ (Linux/GCC) and
//   libc++ (macOS/Clang) implement them differently, so the same seed gives
//   different numbers. We hit this in CI: Linux generated different test
//   data and different HNSW node levels than macOS, and a test that passed
//   locally failed on GitHub.
//
//   The classes below compute every value from the engine's raw output with
//   fixed, documented formulas, so they are identical on every platform.
//   They mirror the std interface (construct with parameters, call with an
//   engine), so switching is a one-word change.
//
// USED BY
//   HNSWIndex::random_level() (node levels), all tests, the demo and the
//   benchmarks.

#pragma once

#include <cmath>
#include <cstdint>
#include <iterator>
#include <utility>

namespace vecdb {

// Uniform double in [0, 1) with 53 random bits (a double's full precision).
// Works with 32-bit engines (mt19937: two draws) and 64-bit ones
// (mt19937_64: one draw).
template <typename Engine>
double uniform01(Engine& rng) {
    static_assert(Engine::min() == 0, "engine must start at 0");
    std::uint64_t bits;
    if constexpr (Engine::max() >= 0xFFFFFFFFFFFFFFFFull) {
        bits = static_cast<std::uint64_t>(rng());
    } else {
        static_assert(Engine::max() == 0xFFFFFFFFu, "expected a 32- or 64-bit engine");
        const std::uint64_t hi = static_cast<std::uint64_t>(rng());
        const std::uint64_t lo = static_cast<std::uint64_t>(rng());
        bits = (hi << 32) | lo;
    }
    return static_cast<double>(bits >> 11) * 0x1.0p-53;  // top 53 bits / 2^53
}

// Uniform real number in [a, b).
template <typename Real = double>
class PortableUniformReal {
public:
    explicit PortableUniformReal(Real a = 0, Real b = 1) : a_(a), b_(b) {}
    template <typename Engine>
    Real operator()(Engine& rng) const {
        return static_cast<Real>(a_ + (b_ - a_) * uniform01(rng));
    }

private:
    Real a_, b_;
};

// Uniform integer in [lo, hi] (both inclusive). Uses floor(u * range): the
// bias is below 2^-53 per value, far below anything a test could notice.
template <typename Int = int>
class PortableUniformInt {
public:
    explicit PortableUniformInt(Int lo = 0, Int hi = 1) : lo_(lo), hi_(hi) {}
    template <typename Engine>
    Int operator()(Engine& rng) const {
        const double range = static_cast<double>(hi_) - static_cast<double>(lo_) + 1.0;
        const auto offset = static_cast<std::uint64_t>(uniform01(rng) * range);
        return static_cast<Int>(static_cast<std::uint64_t>(lo_) + offset);
    }

private:
    Int lo_, hi_;
};

// Normal (Gaussian) distribution via the Box-Muller transform: two uniforms
// in, one normal value out (the second value Box-Muller could produce is
// discarded, which keeps the class stateless and the sequence simple).
template <typename Real = double>
class PortableNormal {
public:
    explicit PortableNormal(Real mean = 0, Real stddev = 1) : mean_(mean), stddev_(stddev) {}
    template <typename Engine>
    Real operator()(Engine& rng) const {
        const double u1 = 1.0 - uniform01(rng);  // (0, 1]: log(u1) is finite
        const double u2 = uniform01(rng);
        const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
        return static_cast<Real>(mean_ + stddev_ * z);
    }

private:
    Real mean_, stddev_;
};

// Fisher-Yates shuffle with PortableUniformInt (std::shuffle's exact
// sequence is implementation-defined).
template <typename RandomIt, typename Engine>
void portable_shuffle(RandomIt first, RandomIt last, Engine&& rng) {
    const auto n = static_cast<std::size_t>(std::distance(first, last));
    for (std::size_t i = n; i > 1; --i) {
        const std::size_t j = PortableUniformInt<std::size_t>(0, i - 1)(rng);
        using std::swap;
        swap(first[static_cast<std::ptrdiff_t>(i - 1)], first[static_cast<std::ptrdiff_t>(j)]);
    }
}

}  // namespace vecdb
