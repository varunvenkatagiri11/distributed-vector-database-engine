#include <chrono>
#include <iostream>
#include <random>

#include "vecdb/hnsw_index.h"

int main() {
    constexpr std::size_t kDim = 128, kN = 10000, kQueries = 100, kK = 10;
    vecdb::HnswIndex index({.dim = kDim});
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    auto rand_vec = [&] {
        vecdb::Vector v(kDim);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kN; ++i) index.insert(i, rand_vec());
    auto t1 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kQueries; ++i) index.search(rand_vec(), kK);
    auto t2 = std::chrono::steady_clock::now();

    using ms = std::chrono::duration<double, std::milli>;
    std::cout << "insert " << kN << " vectors: " << ms(t1 - t0).count() << " ms\n"
              << "search avg latency:  " << ms(t2 - t1).count() / kQueries << " ms\n";
}
