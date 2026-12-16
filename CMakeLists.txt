# =============================================================================
# CMakeLists.txt: how to build the whole project
# =============================================================================
# PURPOSE
#   Describes every build product and how they depend on each other:
#     vecdb_core          static library with ALL engine code (distances,
#                         storage, exact index, HNSW, WAL, thread pool)
#     vecdb-node          storage node server   (links vecdb_core)
#     vecdb-coordinator   coordinator server    (links vecdb_core)
#     vecdb_tests         GoogleTest suite      (links vecdb_core)
#     bench_exact         exact-search benchmark
#     bench_wal           write-ahead log append benchmark (sync modes, group commit)
#     bench_storage       persistent storage + recovery benchmark (run via
#                         benchmarks/run_storage_benchmark.py)
#     inspect_hnsw_graph  demo that builds and prints HNSW graphs
#   Compiling the engine once into a library, then linking it into each
#   program, means each source file is compiled only once.
#
# COMMON COMMANDS
#   cmake -S . -B build && cmake --build build --parallel   configure + build
#   ctest --test-dir build --output-on-failure              run all tests
#
# OPTIONS (-D<name>=ON/OFF)
#   VECDB_BUILD_TESTS       build the test suite (default ON)
#   VECDB_BUILD_BENCHMARKS  build benchmarks     (default ON)
#   VECDB_SANITIZE          ASan + UBSan build   (default OFF, see below)
#   VECDB_TSAN              ThreadSanitizer build (default OFF, see below)

cmake_minimum_required(VERSION 3.20)
project(distributed_vector_db VERSION 0.1.0 LANGUAGES CXX)

# C++20 everywhere (std::span, designated initializers, defaulted ==).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # compile_commands.json for editors/clangd

# Optimized build unless asked otherwise (-DCMAKE_BUILD_TYPE=Debug).
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VECDB_BUILD_TESTS "Build tests" ON)
option(VECDB_BUILD_BENCHMARKS "Build benchmarks" ON)

# The platform's thread library (pthreads), needed by ThreadPool.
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

# -DVECDB_TSAN=ON instead instruments everything with ThreadSanitizer, which
# finds DATA RACES: two threads touching the same memory without
# synchronization, at least one of them writing. ASan cannot see these (bug 13
# in DESIGN_CHOICES.md slipped past it). TSan can't be combined with ASan, so
# it needs its own build dir:
#   cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DVECDB_TSAN=ON
option(VECDB_TSAN "Build with ThreadSanitizer" OFF)
if(VECDB_TSAN)
  if(VECDB_SANITIZE)
    message(FATAL_ERROR "VECDB_TSAN and VECDB_SANITIZE cannot be combined; use separate build dirs")
  endif()
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=thread)
endif()

# ---- Engine library ------------------------------------------------------------
# PUBLIC include dir: anything linking vecdb_core automatically finds the
# headers in include/vecdb/. Warnings are strict for engine code only.
add_library(vecdb_core
  src/core/distance.cpp
  src/core/exact_index.cpp
  src/hnsw/hnsw_index.cpp
  src/storage/vector_store.cpp
  src/storage/durable_index.cpp
  src/storage/fault_injection.cpp
  src/storage/file_sync.cpp
  src/storage/serialization.cpp
  src/storage/snapshot.cpp
  src/storage/wal.cpp
  src/concurrency/thread_pool.cpp
)
target_include_directories(vecdb_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vecdb_core PUBLIC Threads::Threads)
target_compile_options(vecdb_core PRIVATE -Wall -Wextra -Wpedantic)

# ---- Server programs -------------------------------------------------------------
add_executable(vecdb-node src/node/main.cpp)
target_link_libraries(vecdb-node PRIVATE vecdb_core)

add_executable(vecdb-coordinator src/coordinator/main.cpp)
target_link_libraries(vecdb-coordinator PRIVATE vecdb_core)

# ---- Tests -------------------------------------------------------------------------
# GoogleTest is downloaded at configure time (pinned version), so nothing has
# to be installed. gtest_discover_tests registers every TEST() with ctest
# individually, so failures are reported per test.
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
    tests/test_hnsw_search_insert.cpp
    tests/test_hnsw_hierarchy.cpp
    tests/test_hnsw_correctness.cpp
    tests/test_hnsw_params.cpp
    tests/test_serialization.cpp
    tests/test_wal.cpp
    tests/test_durable_index.cpp
    tests/test_snapshot.cpp
    tests/test_checkpoint.cpp
    tests/test_crash_recovery.cpp
    tests/test_shared_mutex.cpp
    tests/test_vector_store.cpp
  )
  target_link_libraries(vecdb_tests PRIVATE vecdb_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(vecdb_tests)
endif()

if(VECDB_BUILD_BENCHMARKS)
  # Exact-search baseline: max-heap vs full-sort latency, throughput, memory.
  # Driven by benchmarks/run_exact_baseline.py. Build in Release for numbers.
  add_executable(bench_exact benchmarks/bench_exact.cpp)
  target_link_libraries(bench_exact PRIVATE vecdb_core)

  # HNSW vs exact search (build time, latency, memory, result IDs for recall).
  # Driven by benchmarks/run_hnsw_benchmark.py, which also runs hnswlib/FAISS.
  add_executable(bench_hnsw benchmarks/bench_hnsw.cpp)
  target_link_libraries(bench_hnsw PRIVATE vecdb_core)

  # HNSW tuning: recall / latency / memory for M, ef_construction, ef_search.
  # Prints Markdown; benchmarks/results/hnsw_params.md is a saved run.
  add_executable(bench_hnsw_params benchmarks/bench_hnsw_params.cpp)
  target_link_libraries(bench_hnsw_params PRIVATE vecdb_core)

  # Durability cost: WAL appends per SyncMode, group commit, durable vs plain
  # inserts, startup replay time. benchmarks/results/wal_benchmark.md is a saved run.
  add_executable(bench_wal benchmarks/bench_wal.cpp)
  target_link_libraries(bench_wal PRIVATE vecdb_core)
  add_executable(bench_storage benchmarks/bench_storage.cpp)
  target_link_libraries(bench_storage PRIVATE vecdb_core)
endif()

# Builds a small HNSW graph by hand and prints its structure.
add_executable(inspect_hnsw_graph examples/inspect_hnsw_graph.cpp)
target_link_libraries(inspect_hnsw_graph PRIVATE vecdb_core)

# `cmake --install` copies the two servers into <prefix>/bin (used by the Dockerfile).
install(TARGETS vecdb-node vecdb-coordinator RUNTIME DESTINATION bin)
