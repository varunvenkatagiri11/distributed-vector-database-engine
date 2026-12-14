// =============================================================================
// node/main.cpp: entry point of the storage/query node (vecdb-node)
// =============================================================================
//
// PURPOSE
//   A storage node is one worker machine of the distributed database. It
//   will:
//     * hold one or more SHARDS (subsets of the vectors), each an HNSWIndex
//       plus a write-ahead log for durability;
//     * serve the VectorService gRPC API (proto/vecdb.proto): insert,
//       delete, search on its shards;
//     * register with the coordinator and send heartbeats, so the
//       coordinator knows which shards live where.
//
// CURRENT STATE
//   A placeholder that starts, creates an empty index and exits. The gRPC
//   server, shard management and coordinator registration are roadmap items.
//
// CONFIGURATION (environment variables, as set in docker-compose.yml)
//   VECDB_NODE_PORT          port to serve VectorService on (default 50051)
//   VECDB_COORDINATOR_ADDR   host:port of the coordinator (not used yet)

#include <cstdlib>
#include <iostream>

#include "vecdb/hnsw_index.h"

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;  // no command-line options yet; configuration is via env vars

    const char* port = std::getenv("VECDB_NODE_PORT");
    std::cout << "vecdb-node starting on port " << (port ? port : "50051") << std::endl;

    // One empty shard with default parameters (dim 128, M 16).
    vecdb::HNSWIndex index({});
    std::cout << "index ready (dim=128, size=" << index.size() << ")" << std::endl;

    // TODO: start gRPC server, register with coordinator, serve requests.
    return 0;
}
