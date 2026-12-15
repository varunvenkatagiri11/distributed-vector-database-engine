// inspect_hnsw_graph: builds HNSW graph structures, navigates them and
// prints what they look like, from a hand-built toy graph to a 10,000-node
// NSW graph constructed by the insertion algorithm.
//
//   Part 1: a tiny graph with hand-picked levels and edges, small enough to
//           read every adjacency list.
//   Part 2: greedy search navigating that hand-built graph.
//   Part 3: 10,000 nodes with RANDOM levels (no edges), to show the layered
//           shape the level distribution produces.
//   Part 4: an NSW graph built dynamically with insert_single_layer(),
//           searched and compared with exact brute force.
//   Part 5: the full multi-layer HNSW graph built with insert() on the same
//           data, its layers, and how it compares with Part 4.
//
// Run: ./build/inspect_hnsw_graph

#include <cstdio>
#include <iostream>
#include <random>
#include <set>

#include "vecdb/exact_index.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;

namespace {

void print_invariants(const HNSWIndex& g) {
    const auto problems = g.check_invariants();
    if (problems.empty()) {
        std::cout << "  invariants: OK\n";
        return;
    }
    std::cout << "  invariants: " << problems.size() << " problem(s)\n";
    for (const auto& p : problems) std::cout << "    - " << p << "\n";
}

}  // namespace

int main() {
    // ---------------------------------------------------------------------
    // Part 1: hand-built graph
    //
    // Six points on a 2-D grid. Levels are chosen by hand so the layers are
    // easy to see:
    //
    //   layer 2:  A
    //   layer 1:  A ------- D ------- F
    //   layer 0:  A -- B -- C -- D -- E -- F     (plus A--C, D--F shortcuts)
    // ---------------------------------------------------------------------
    std::cout << "=== Part 1: hand-built graph ===\n\n";
    HNSWParams p;
    p.dim = 2;
    p.M = 2;  // M0 = 4 on layer 0
    HNSWIndex g(p);

    const NodeId A = g.add_node(1000, {0.f, 0.f}, 2);
    const NodeId B = g.add_node(1001, {1.f, 0.f}, 0);
    const NodeId C = g.add_node(1002, {2.f, 0.f}, 0);
    const NodeId D = g.add_node(1003, {3.f, 1.f}, 1);
    const NodeId E = g.add_node(1004, {4.f, 1.f}, 0);
    const NodeId F = g.add_node(1005, {5.f, 2.f}, 1);

    // Layer 0: a chain plus two shortcuts.
    g.connect(A, B, 0);
    g.connect(B, C, 0);
    g.connect(C, D, 0);
    g.connect(D, E, 0);
    g.connect(E, F, 0);
    g.connect(A, C, 0);
    g.connect(D, F, 0);
    // Layer 1: long hops between the three nodes that reach it.
    g.connect(A, D, 1);
    g.connect(D, F, 1);

    std::cout << g.describe() << "\n";
    print_invariants(g);
    std::cout << "  distance(A, F) = " << g.distance(A, F)
              << "   (squared L2 between (0,0) and (5,2))\n";
    std::cout << "  node_of(1003) = " << *g.node_of(1003) << ", external_id(D) = "
              << g.external_id(D) << "\n";

    // Rejected operations leave the graph unchanged.
    try {
        g.add_edge(B, A, 1);  // B only reaches layer 0
    } catch (const std::exception& e) {
        std::cout << "  rejected as expected: " << e.what() << "\n";
    }

    // ---------------------------------------------------------------------
    // Part 2: greedy navigation of the hand-built graph
    // ---------------------------------------------------------------------
    std::cout << "\n=== Part 2: greedy search on the hand-built graph ===\n\n";
    const char* names = "ABCDEF";
    auto show_walk = [&](const Vector& q, NodeId from, int layer) {
        const auto r = g.greedy_search(q, from, layer);
        std::cout << "  query (" << q[0] << ", " << q[1] << ") from " << names[from]
                  << " on layer " << layer << ":  ";
        for (std::size_t i = 0; i < r.path.size(); ++i) {
            std::cout << (i ? " -> " : "") << names[r.path[i]] << " ("
                      << g.distance(q, r.path[i]) << ")";
        }
        std::cout << "\n    stopped at " << names[r.node] << ", " << r.stats.hops << " hops, "
                  << r.stats.distance_computations << " distance computations\n";
    };
    show_walk({4.8f, 1.9f}, A, 0);  // walks the layer-0 chain to F
    show_walk({4.8f, 1.9f}, A, 1);  // same target via layer-1 long links
    show_walk({0.9f, 0.1f}, F, 0);  // back the other way, to B

    // ---------------------------------------------------------------------
    // Part 3: random levels at scale
    // ---------------------------------------------------------------------
    std::cout << "\n=== Part 3: 10,000 nodes with random levels (M = 16) ===\n\n";
    HNSWParams big;
    big.dim = 8;
    big.M = 16;
    HNSWIndex h(big);
    std::mt19937 rng(1);
    vecdb::PortableNormal<float> coord;
    for (VectorId id = 0; id < 10'000; ++id) {
        Vector v(big.dim);
        for (auto& x : v) x = coord(rng);
        h.add_node(id, v);  // level drawn from the HNSW distribution
    }
    std::cout << h.describe(/*max_nodes=*/3);
    print_invariants(h);
    std::cout << "\n  expected nodes per layer ~ 10000 / 16^layer: 10000, 625, 39, 2.4, ...\n"
              << "  (no edges: add_node() only places nodes; Part 4 wires a graph)\n";

    // ---------------------------------------------------------------------
    // Part 4: an NSW graph built dynamically, one insert at a time
    // ---------------------------------------------------------------------
    std::cout << "\n=== Part 4: NSW graph built with insert_single_layer() ===\n\n";
    constexpr std::size_t kN = 10'000, kDim = 32, kQueries = 200, kK = 10;
    HNSWParams np;
    np.dim = kDim;
    np.M = 16;               // up to 32 links per node on layer 0
    np.ef_construction = 100;
    HNSWIndex nsw(np);
    ExactIndex exact(kDim);
    std::mt19937 drng(2026);
    vecdb::PortableNormal<float> dc;
    std::vector<Vector> data(kN, Vector(kDim));
    for (VectorId id = 0; id < kN; ++id) {
        for (auto& x : data[id]) x = dc(drng);
        nsw.insert_single_layer(id, data[id]);
        exact.insert(id, data[id]);
    }
    // One fixed query set, reused for Parts 4 and 5 so they are comparable.
    std::vector<Vector> queries(kQueries, Vector(kDim));
    for (auto& q : queries)
        for (auto& x : q) x = dc(drng);
    std::cout << nsw.describe(/*max_nodes=*/2);
    print_invariants(nsw);

    // Search quality: compare with exact brute force on fresh queries.
    for (std::size_t ef : {16u, 32u, 64u, 128u}) {
        std::size_t hits = 0, dist_comps = 0;
        for (const auto& q : queries) {
            std::set<VectorId> truth;
            for (const auto& r : exact.search(q, kK)) truth.insert(r.id);
            SearchStats st;
            for (const auto& r : nsw.search_single_layer(q, kK, ef, &st)) hits += truth.count(r.id);
            dist_comps += st.distance_computations;
        }
        std::printf("  ef %4zu: recall@10 %.3f, %6.0f distance computations/query (brute force: %zu)\n",
                    ef, static_cast<double>(hits) / (kQueries * kK),
                    static_cast<double>(dist_comps) / kQueries, kN);
    }

    // ---------------------------------------------------------------------
    // Part 5: the hierarchical graph, built with insert()
    // ---------------------------------------------------------------------
    std::cout << "\n=== Part 5: multi-layer HNSW graph built with insert() ===\n\n";
    HNSWIndex hnsw(np);  // same parameters and data as Part 4
    for (VectorId id = 0; id < kN; ++id) hnsw.insert(id, data[id]);
    std::cout << hnsw.describe(/*max_nodes=*/0);
    print_invariants(hnsw);
    std::cout << "  entry point node " << *hnsw.entry_point() << " is on layers 0.."
              << hnsw.level(*hnsw.entry_point()) << "\n\n";

    // Same queries as Part 4: recall and work, single-layer vs hierarchical.
    std::cout << "            ---- NSW (Part 4) ----    ---- HNSW ----\n"
              << "     ef     recall   dist/query      recall   dist/query\n";
    for (std::size_t ef : {16u, 32u, 64u, 128u}) {
        std::size_t hits_nsw = 0, hits_hnsw = 0, dc_nsw = 0, dc_hnsw = 0;
        for (const auto& q : queries) {
            std::set<VectorId> truth;
            for (const auto& r : exact.search(q, kK)) truth.insert(r.id);
            SearchStats a, b;
            for (const auto& r : nsw.search_single_layer(q, kK, ef, &a)) hits_nsw += truth.count(r.id);
            for (const auto& r : hnsw.search(q, kK, ef, &b)) hits_hnsw += truth.count(r.id);
            dc_nsw += a.distance_computations;
            dc_hnsw += b.distance_computations;
        }
        std::printf("  %5zu      %.3f   %10.0f       %.3f   %10.0f\n", ef,
                    static_cast<double>(hits_nsw) / (kQueries * kK),
                    static_cast<double>(dc_nsw) / kQueries,
                    static_cast<double>(hits_hnsw) / (kQueries * kK),
                    static_cast<double>(dc_hnsw) / kQueries);
    }
    return 0;
}
