# =============================================================================
# Dockerfile: container image for vecdb-node and vecdb-coordinator
# =============================================================================
# PURPOSE
#   Packages both server binaries into one small image, used by
#   docker-compose.yml (which picks the binary to run with `command:`).
#
# MULTI-STAGE BUILD
#   Stage 1 ("build") has the compiler and CMake, and compiles a Release
#   build without tests or benchmarks. Stage 2 starts from a clean Ubuntu and
#   copies in only the installed binaries, so the final image contains no
#   compiler, sources or build files.

# ---- Stage 1: build ---------------------------------------------------------
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DVECDB_BUILD_TESTS=OFF -DVECDB_BUILD_BENCHMARKS=OFF \
 && cmake --build build \
 && cmake --install build --prefix /opt/vecdb

# ---- Stage 2: runtime image -------------------------------------------------
FROM ubuntu:24.04
COPY --from=build /opt/vecdb/bin /usr/local/bin
# 50050 = coordinator, 50051 = node (documentation only; compose maps ports).
EXPOSE 50050 50051
# Default program; docker-compose overrides it per service.
CMD ["vecdb-node"]
