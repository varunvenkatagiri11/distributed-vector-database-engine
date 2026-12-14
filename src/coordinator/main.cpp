// =============================================================================
// coordinator/main.cpp: entry point of the cluster coordinator (vecdb-coordinator)
// =============================================================================
//
// PURPOSE
//   The coordinator is the front door and the brain of the cluster. It will:
//     * track MEMBERSHIP: which storage nodes are alive (RegisterNode and
//       Heartbeat RPCs in proto/vecdb.proto);
//     * own the SHARD MAP: which node holds which shard of each collection;
//     * ROUTE writes: send each insert/delete to the node owning its shard;
//     * FAN OUT searches: send a query to every shard in parallel, then MERGE
//       the per-shard top-k lists into one global top-k (the same bounded
//       max-heap idea ExactIndex::search uses).
//   Clients only talk to the coordinator's VectorService.
//
// CURRENT STATE
//   A placeholder that prints its port and exits. Everything above is on the
//   roadmap.
//
// CONFIGURATION (environment variables, as set in docker-compose.yml)
//   VECDB_COORDINATOR_PORT   port to serve on (default 50050)

#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;  // no command-line options yet; configuration is via env vars

    const char* port = std::getenv("VECDB_COORDINATOR_PORT");
    std::cout << "vecdb-coordinator starting on port " << (port ? port : "50050") << std::endl;

    // TODO: start gRPC server, shard map, fan-out search + merge.
    return 0;
}
