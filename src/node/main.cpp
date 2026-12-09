// Storage/query node: owns a set of shards and serves VectorService (see proto/).
#include <cstdlib>
#include <iostream>

#include "vecdb/hnsw_index.h"

int main(int argc, char** argv) {
    const char* port = std::getenv("VECDB_NODE_PORT");
    std::cout << "vecdb-node starting on port " << (port ? port : "50051") << std::endl;
    vecdb::HnswIndex index({});
    std::cout << "index ready (dim=128, size=" << index.size() << ")" << std::endl;
    // TODO: start gRPC server, register with coordinator, serve requests.
    return 0;
}
