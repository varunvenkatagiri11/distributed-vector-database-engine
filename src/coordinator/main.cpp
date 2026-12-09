// Coordinator: tracks cluster membership, routes requests to shards, merges top-k.
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
    const char* port = std::getenv("VECDB_COORDINATOR_PORT");
    std::cout << "vecdb-coordinator starting on port " << (port ? port : "50050") << std::endl;
    // TODO: start gRPC server, shard map, fan-out search + merge.
    return 0;
}
