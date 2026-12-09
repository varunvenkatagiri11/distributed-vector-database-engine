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

add_library(vecdb_core
  src/core/distance.cpp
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
    tests/test_hnsw.cpp
  )
  target_link_libraries(vecdb_tests PRIVATE vecdb_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(vecdb_tests)
endif()

if(VECDB_BUILD_BENCHMARKS)
  add_executable(bench_search benchmarks/bench_search.cpp)
  target_link_libraries(bench_search PRIVATE vecdb_core)
endif()

install(TARGETS vecdb-node vecdb-coordinator RUNTIME DESTINATION bin)
