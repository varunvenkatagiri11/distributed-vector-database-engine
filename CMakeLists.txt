cmake_minimum_required(VERSION 3.20)
project(distributed_vector_db VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VECDB_BUILD_TESTS "Build tests" ON)
option(VECDB_BUILD_BENCHMARKS "Build benchmarks" ON)

find_package(Threads REQUIRED)

# ---- Sanitizers ---------------------------------------------------------------
# -DVECDB_SANITIZE=ON instruments every target (library, binaries, tests, and
# GoogleTest itself) with:
#   AddressSanitizer (ASan)          out-of-bounds access, use-after-free,
#                                    double free, memory leaks (on Linux)
#   UndefinedBehaviorSanitizer (UBSan) signed overflow, misaligned or null
#                                    access, invalid shifts, bad enum/bool values
# -fno-sanitize-recover=all turns every UBSan report into a hard failure, so
# ctest fails instead of just printing a warning. Use a separate build dir:
#   cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DVECDB_SANITIZE=ON
option(VECDB_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
if(VECDB_SANITIZE)
  set(VECDB_SANITIZER_FLAGS
    -fsanitize=address,undefined
    -fno-sanitize-recover=all
    -fno-omit-frame-pointer   # readable stack traces in reports
  )
  add_compile_options(${VECDB_SANITIZER_FLAGS} -g)
  add_link_options(${VECDB_SANITIZER_FLAGS})
endif()

add_library(vecdb_core
  src/core/distance.cpp
  src/core/exact_index.cpp
  src/hnsw/hnsw_index.cpp
  src/storage/wal.cpp
  src/concurrency/thread_pool.cpp
)
target_include_directories(vecdb_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vecdb_core PUBLIC Threads::Threads)
target_compile_options(vecdb_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(vecdb-node src/node/main.cpp)
target_link_libraries(vecdb-node PRIVATE vecdb_core)

add_executable(vecdb-coordinator src/coordinator/main.cpp)
target_link_libraries(vecdb-coordinator PRIVATE vecdb_core)

if(VECDB_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(vecdb_tests
    tests/test_distance.cpp
    tests/test_exact_index.cpp
    tests/test_exact_search.cpp
    tests/test_edge_cases.cpp
    tests/test_hnsw.cpp
  )
  target_link_libraries(vecdb_tests PRIVATE vecdb_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(vecdb_tests)
endif()

if(VECDB_BUILD_BENCHMARKS)
  add_executable(bench_search benchmarks/bench_search.cpp)
  target_link_libraries(bench_search PRIVATE vecdb_core)

  # Exact-search baseline: max-heap vs full-sort latency, throughput, memory.
  # Driven by benchmarks/run_exact_baseline.py. Build in Release for numbers.
  add_executable(bench_exact benchmarks/bench_exact.cpp)
  target_link_libraries(bench_exact PRIVATE vecdb_core)
endif()

install(TARGETS vecdb-node vecdb-coordinator RUNTIME DESTINATION bin)
