FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DVECDB_BUILD_TESTS=OFF -DVECDB_BUILD_BENCHMARKS=OFF \
 && cmake --build build \
 && cmake --install build --prefix /opt/vecdb

FROM ubuntu:24.04
COPY --from=build /opt/vecdb/bin /usr/local/bin
EXPOSE 50050 50051
CMD ["vecdb-node"]
