// =============================================================================
// hnsw_index.h: Hierarchical Navigable Small World (HNSW) graph index
// =============================================================================
//
// PURPOSE
//   The engine's fast, approximate nearest-neighbor index. Instead of scanning
//   every vector like ExactIndex, it walks a layered proximity graph and
//   measures only a small fraction of the vectors per query (a few percent at
//   10,000 vectors, far less at millions) while finding ~95-99% of the true
//   nearest neighbors, depending on the ef parameter.
//
// HOW IT FITS
//   Vectors and distances come from a VectorStore (shared with ExactIndex).
//   This class adds the graph: per-node, per-layer adjacency lists, the entry
//   point, and the algorithms that build and search it. ExactIndex is used in
//   tests and the demo to measure this index's recall.
//
// READING ORDER
//   1. The overview comment below (what layers, levels and links are).
//   2. HNSWParams (the tuning knobs).
//   3. The public methods, grouped: building the structure, single-layer
//      search, single-layer insertion, hierarchical insert/search, inspection.
//   4. hnsw_index.cpp, whose sections follow the same order.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "vecdb/types.h"
#include "vecdb/vector_store.h"

namespace vecdb {

// =============================================================================
// HNSW: Hierarchical Navigable Small World graph
// =============================================================================
//
// HNSW finds approximate nearest neighbors by walking a graph instead of
// scanning every vector. The graph is organised in LAYERS, like an express
// train network laid over local stops:
//
//   layer 2:   A ------------------------- F             few nodes, long hops
//   layer 1:   A -------- C -------- E --- F             more nodes
//   layer 0:   A -- B -- C -- D -- E -- F -- G -- H      every node, short hops
//
// * Every node lives on layer 0. Each node is also given a random LEVEL L
//   when it is added, and it appears on every layer 0..L. Levels follow an
//   exponential distribution, so each higher layer holds roughly 1/M as many
//   nodes as the one below it.
// * On each layer a node keeps an ADJACENCY LIST: the IDs of up to M nodes
//   (M0 on layer 0, usually 2*M) that are close to it on that layer.
// * The ENTRY POINT is a node on the top layer (MAX LAYER). A search starts
//   there, greedily hops toward the query on the sparse top layer, then
//   drops down a layer and repeats, finishing on the dense layer 0.
//
// What is implemented so far:
//   * the DATA STRUCTURE: nodes, levels, adjacency lists, entry point and
//     max layer, plus inspection tools (stats, describe, check_invariants);
//     edges can be added by hand with add_edge() / connect() / set_neighbors();
//   * SINGLE-LAYER algorithms, the building blocks of full HNSW:
//       greedy_search()        walk toward the query, one best hop at a time
//       search_layer()         beam search keeping the best `ef` candidates
//       select_neighbors()     the HNSW pruning heuristic
//       insert_single_layer()  build a navigable graph on layer 0 (NSW)
//       search_single_layer()  k-NN query over that graph
//   * full HIERARCHICAL HNSW, built from those blocks:
//       insert()               random level, greedy descent, link every layer
//       search()               greedy descent, then beam search on layer 0
//
// Storage
// -------
// Vectors live in a VectorStore, the same class ExactIndex uses: one
// contiguous float buffer, the same validation rules (dimension, duplicates,
// NaN/inf, cosine zero vectors) and the same distance functions.
//
// A graph node is identified by a NodeId, which is simply the vector's row in
// the VectorStore (0, 1, 2, ... in insertion order). Using the dense row
// number instead of the caller's 64-bit VectorId means:
//   * adjacency lists store 4-byte NodeIds instead of 8-byte VectorIds,
//     halving the size of the graph's largest component;
//   * a node's vector, level and links are found by array indexing, with no
//     hash lookup on the hot path.
//
// Thread safety
// -------------
// * Any number of threads may SEARCH one index at the same time: searches
//   only read the graph, and each borrows its own scratch space from a pool
//   (VisitedPool below).
// * Inserts and other modifications must not run at the same time as each
//   other or as any search. The caller provides that exclusion;
//   DurableHNSWIndex does it with a reader/writer lock (searches shared,
//   inserts exclusive).

// Dense internal node number == row in the VectorStore. 32 bits caps the
// index at ~4.29 billion vectors, far beyond what one node will hold.
using NodeId = std::uint32_t;

// Tuning knobs. Defaults are the values commonly used in the HNSW paper and
// in hnswlib, a reasonable starting point for 128-dimension data.
// -----------------------------------------------------------------------------
// HNSWParams: the tuning knobs of the index
// -----------------------------------------------------------------------------
//
// PURPOSE
//   HNSW trades accuracy (recall), speed and memory against each other, and
//   three parameters control that trade-off:
//
//   parameter        fixed when   raises             costs
//   ---------------  -----------  -----------------  ---------------------------
//   M                build time   recall, robustness memory (links per node),
//                                                    slower inserts and queries
//   ef_construction  build time   graph quality ->   slower inserts only
//                                 recall at any ef
//   ef_search        query time   recall             slower queries only
//
//   Typical tuning: pick M for the memory you can afford (12-48), pick
//   ef_construction high enough that recall stops improving (100-400), then
//   turn ef_search up or down per query to hit the recall you need. Only
//   ef_search can change after the index is built (set_ef_search(), or the
//   `ef` argument of search()); M and ef_construction shape the graph itself.
//
//   benchmarks/bench_hnsw_params.cpp measures all three on real data, and
//   benchmarks/results/hnsw_params.md records the results.
struct HNSWParams {
    std::size_t dim = 128;       // components per vector
    Metric metric = Metric::L2;  // distance used for every comparison

    // M: GRAPH CONNECTIVITY. Maximum neighbors per node on layers >= 1.
    //   Larger M = more paths between regions, so searches get stuck less
    //   and recall rises, especially in high dimensions. But every node
    //   stores up to M links per upper layer and M0 on layer 0, so graph
    //   memory grows linearly with M, and each search step measures more
    //   neighbors. Must be >= 2; it also sets the level distribution
    //   (mL = 1 / ln M: larger M = fewer, sparser upper layers).
    std::size_t M = 16;

    // Maximum neighbors per node on layer 0. 0 means "use 2 * M", the value
    // recommended by the paper: layer 0 holds every node, so extra links
    // there pay off most.
    std::size_t M0 = 0;

    // ef_construction: INSERTION SEARCH BREADTH. When a vector is inserted,
    //   the index beam-searches each of its layers keeping this many
    //   candidates, then picks the M best-placed as neighbors. A wider beam
    //   finds the new node's true neighbors more often, so the graph is
    //   better and every later query benefits. Costs only build time
    //   (roughly linear in ef_construction). Values below M are raised to M,
    //   since the beam must hold at least M candidates to choose from.
    //   Must be >= 1.
    std::size_t ef_construction = 200;

    // ef_search: QUERY SEARCH BREADTH. Default size of the result heap in
    //   search(): the beam keeps the ef_search best nodes found so far and
    //   only stops when no unexplored candidate can improve them. Larger =
    //   higher recall, more distance computations per query. Raised to k for
    //   queries asking for more than ef_search results. ef_search >= size()
    //   makes search exhaustive on a connected graph. Must be >= 1. Can be
    //   changed later with set_ef_search(), or overridden per query.
    std::size_t ef_search = 50;

    // prune_alpha: HOW AGGRESSIVELY NEIGHBOR LISTS ARE PRUNED. A candidate
    //   link to c is dropped as redundant when some already-kept neighbor s
    //   is closer to c than the node itself is, by this factor:
    //   prune_alpha * d(c, s) < d(c, node). 1.0 is the rule of the original
    //   HNSW paper. Values above 1 (DiskANN's "robust prune") keep links to
    //   candidates that are only marginally covered, which preserves the
    //   long-range links that join separate clusters: with 1.0, two clusters
    //   far apart disconnected in about half of 300 random builds in our
    //   tests; with 1.02 or more, in none. Larger values cost recall on
    //   ordinary data (1.2 lowered recall@10 from 0.981 to 0.967 at
    //   ef_search 40 on 100K vectors), while 1.05 kept it at 0.985. Ignored
    //   for Metric::InnerProduct, whose distances can be negative. Must be >= 1.
    double prune_alpha = 1.05;

    // Seed for the level generator, so the same inserts always build the
    // same graph (reproducible tests and benchmarks).
    std::uint64_t seed = 42;

    // Highest level a node may be assigned. With M = 16, reaching level 16
    // would need ~16^16 nodes, so the cap only guards against pathological
    // random draws.
    int max_level = 16;
};

// A node and its distance to some reference vector (usually the query).
// Ordered by (distance, node): ties go to the smaller NodeId, so every
// search is deterministic.
struct Candidate {
    NodeId node;
    float distance;

    bool operator==(const Candidate&) const = default;
};

// Work counters filled in by the search functions, to see how much of the
// graph a search touched.
struct SearchStats {
    std::size_t hops = 0;                   // greedy moves / beam expansions
    std::size_t visited = 0;                // distinct nodes looked at
    std::size_t distance_computations = 0;  // calls to the distance function
};

// Approximate heap memory held by an index, in bytes, by component.
// Counts reserved capacity (what is actually allocated), not just what is in
// use. The hash map's figure is an estimate from its bucket and node counts,
// since the standard library does not expose its exact allocations.
struct MemoryUsage {
    std::size_t vectors = 0;    // the contiguous float buffer: ~size * dim * 4
    std::size_t ids = 0;        // row -> ID array and ID -> row hash map
    std::size_t graph = 0;      // adjacency lists and in-degree counters: grows with M
    std::size_t total() const noexcept { return vectors + ids + graph; }
};

// Result of greedy_search().
struct GreedyResult {
    NodeId node;               // where the walk stopped (a local minimum)
    float distance;            // its distance to the query
    std::vector<NodeId> path;  // every node the walk stood on, entry first
    SearchStats stats;
};

// Per-layer summary returned by HNSWIndex::stats().
struct LayerStats {
    int layer = 0;
    std::size_t nodes = 0;          // nodes present on this layer
    std::size_t edges = 0;          // directed edges (adjacency entries)
    std::size_t min_degree = 0;     // fewest neighbors of any node here
    std::size_t max_degree = 0;     // most neighbors of any node here
    double avg_degree = 0;          // edges / nodes
    std::size_t isolated = 0;       // nodes with no neighbors on this layer
    std::size_t no_incoming = 0;    // nodes no other node links to (excluding
                                    // the entry point): unreachable by search
};

class HNSWIndex {
public:
    // Creates an empty graph. Throws std::invalid_argument if dim == 0,
    // M < 2, M0 (when given) < M, or max_level is outside [0, 31].
    explicit HNSWIndex(HNSWParams params);

    // ---- Building the structure ---------------------------------------------

    // Stores `v` under `id`, creates a node for it with a random level (see
    // random_level()) and empty adjacency lists, and returns its NodeId.
    // If the new node's level is above max_layer(), it becomes the entry
    // point and max_layer() rises to its level.
    //
    // Throws std::invalid_argument on the same inputs ExactIndex rejects
    // (wrong dimension, duplicate ID, NaN/inf, cosine zero vector).
    // Strong exception guarantee: on any exception nothing changes.
    NodeId add_node(VectorId id, const Vector& v);

    // Same, but with an explicit level instead of a random one. Used by tests
    // and demos to build a known graph. Throws std::invalid_argument if
    // level is outside [0, params().max_level].
    NodeId add_node(VectorId id, const Vector& v, int level);

    // Adds the directed edge from -> to on `layer`: `to` is appended to
    // from's adjacency list there. HNSW edges are directed: the insertion
    // algorithm prunes each node's list independently, so A -> B does not
    // imply B -> A.
    //
    // Throws, leaving the graph unchanged:
    //   std::out_of_range     if either node does not exist, or does not
    //                         reach `layer` (its level is below `layer`);
    //   std::invalid_argument if from == to (self loop) or the edge exists;
    //   std::length_error     if from already has max_degree(layer)
    //                         neighbors on that layer.
    void add_edge(NodeId from, NodeId to, int layer);

    // Adds a -> b and b -> a on `layer`. All checks from add_edge() are made
    // for both directions before either is added, so on an exception neither
    // edge exists.
    void connect(NodeId a, NodeId b, int layer);

    // Replaces node's whole adjacency list on `layer`. This is what the
    // insertion algorithm uses after pruning a list back to its best
    // neighbors. Same checks as add_edge() for every entry, plus the list
    // must not exceed max_degree(layer); on an exception nothing changes.
    void set_neighbors(NodeId node, int layer, std::vector<NodeId> neighbors);

    // Draws a level from the HNSW distribution:
    //     level = floor(-ln(U) * mL),  U uniform in (0, 1],  mL = 1 / ln(M)
    // so P(level >= L) = M^-L: about 1/M of nodes reach layer 1, 1/M^2
    // reach layer 2, and so on. Clamped to params().max_level.
    int random_level();

    // ---- Single-layer search ------------------------------------------------

    // GREEDY SEARCH on one layer: start at `entry`, look at every neighbor of
    // the current node, move to the closest one if it is closer to the query
    // than the current node, and repeat until no neighbor improves. Returns
    // the node where the walk stopped and the path it took.
    //
    // The result is a LOCAL minimum: the best node reachable by always
    // moving closer. On a poorly connected graph that need not be the true
    // nearest neighbor (search_layer() is the more robust version).
    //
    // Visited tracking: a node whose distance has been computed is never
    // computed again. That is safe because the current distance only ever
    // decreases: a node that did not beat an earlier, farther current node
    // cannot beat the current one either.
    //
    // Throws std::invalid_argument for an invalid query (see VectorStore),
    // std::out_of_range if `entry` does not exist or is not on `layer`.
    GreedyResult greedy_search(const Vector& query, NodeId entry, int layer = 0) const;

    // BEAM SEARCH on one layer (Algorithm 2 of the HNSW paper): like greedy
    // search, but keeps the `ef` best nodes found so far instead of one, and
    // keeps expanding the closest unexpanded candidate until no candidate
    // can improve that set. Larger ef = slower but less likely to get stuck
    // in a local minimum. ef >= size() on a connected graph is exhaustive.
    //
    // Returns up to `ef` nodes sorted by (distance, NodeId), closest first.
    // Throws like greedy_search() (for every entry point), and
    // std::invalid_argument if `entry_points` is empty or ef == 0.
    std::vector<Candidate> search_layer(const Vector& query,
                                        std::span<const NodeId> entry_points,
                                        std::size_t ef, int layer = 0,
                                        SearchStats* stats = nullptr) const;

    // NEIGHBOR SELECTION HEURISTIC (Algorithm 4 of the HNSW paper), used to
    // pick a node's neighbors and to prune lists that grew too long.
    //
    // `candidates` must be sorted closest-first by distance to the base node
    // (search_layer() output already is). Walking them in that order, a
    // candidate is KEPT only if it is closer to the base than to every
    // neighbor already kept; otherwise an already-kept neighbor "covers" it
    // (reaching it through that neighbor is just as good). Stops at `m`.
    //
    // Result: neighbors that point in different directions rather than m
    // near-duplicates clustered on one side, which keeps the graph navigable
    // (and connects separate clusters). May return fewer than m.
    std::vector<NodeId> select_neighbors(std::span<const Candidate> candidates,
                                         std::size_t m) const;

    // ---- Single-layer insertion ----------------------------------------------

    // Inserts `v` as a node on LAYER 0 ONLY (level 0) and wires it into the
    // layer-0 graph:
    //   1. find candidate neighbors: search_layer() from the entry point with
    //      ef = params().ef_construction;
    //   2. pick M of them: select_neighbors() for diversity, then the
    //      closest remaining candidates to fill any free slots;
    //   3. connect in both directions: new -> neighbor and neighbor -> new;
    //   4. if a neighbor now has more than max_degree(0) links, prune its
    //      list back to max_degree(0): select_neighbors() over all its links
    //      chooses the diverse ones, any slots it leaves free are refilled
    //      with the closest discarded links ("keep pruned connections"), and
    //      a link that is some node's LAST incoming link is never the one
    //      dropped (when another droppable link exists), so pruning does not
    //      strand nodes.
    //
    // Pruning can drop the neighbor -> new back link (that is normal HNSW
    // behavior: each list keeps only its own best, most diverse links), so
    // edges are not guaranteed to be symmetric afterwards.
    //
    // Errors: throws exactly like add_node() and, for invalid input, leaves
    // the index unchanged.
    NodeId insert_single_layer(VectorId id, const Vector& v);

    // k-NN query over layer 0: search_layer() from the entry point with
    // ef = max(ef, k) (ef = 0 means params().ef_search), returning the best
    // k as {VectorId, distance}, ranked by (distance, VectorId) like
    // ExactIndex. Approximate: quality depends on ef and graph connectivity.
    std::vector<SearchResult> search_single_layer(const Vector& query, std::size_t k,
                                                  std::size_t ef = 0,
                                                  SearchStats* stats = nullptr) const;

    // ---- Hierarchical (multi-layer) HNSW --------------------------------------

    // Inserts `v` into the full multi-layer graph (Algorithm 1 of the HNSW
    // paper):
    //
    //   1. LEVEL: draw a random level L with random_level(); the node will
    //      live on layers 0..L.
    //   2. GREEDY DESCENT: starting at the entry point on the top layer, walk
    //      greedily toward `v` on every layer ABOVE L, each time starting the
    //      next layer from where the previous one stopped. Those layers are
    //      only used as an express route to the right region of the graph;
    //      the new node is not linked there.
    //   3. LINK EACH OF ITS LAYERS: from min(L, max_layer()) down to 0,
    //      beam-search the layer with ef_construction, choose M neighbors
    //      (select_neighbors() + fill), and link both ways with degree limits
    //      and pruning exactly as insert_single_layer() does on layer 0. The
    //      candidates found on one layer are the entry points for the next.
    //   4. ENTRY POINT: if L is above the current max layer, the new node
    //      becomes the entry point and max_layer() rises to L; layers above
    //      the old top start out holding only this node.
    //
    // Errors: throws like add_node(); invalid input changes nothing and does
    // not consume a random level.
    NodeId insert(VectorId id, const Vector& v);

    // Runs every check insert() would make, without changing anything:
    // throws std::invalid_argument for a wrong dimension, a non-finite value,
    // a zero vector under Cosine, or an `id` already in the index, and
    // std::length_error if the index is full. Used by DurableHNSWIndex to
    // reject a bad insert BEFORE logging it, so the write-ahead log only ever
    // holds inserts that will succeed.
    void validate_insert(VectorId id, const Vector& v) const;

    // HNSW k-NN SEARCH (Algorithm 5 of the HNSW paper). Two phases:
    //
    //   1. GREEDY DESCENT through the upper layers: start at the entry point
    //      on max_layer() and, on each layer down to layer 1, walk greedily
    //      to the node closest to the query. Upper layers are sparse with
    //      long links, so this crosses the whole dataset in a few hops and
    //      hands layer 0 a starting point that is already near the query.
    //   2. BOUNDED BEST-FIRST SEARCH on layer 0 (search_layer()) from that
    //      point, with a CANDIDATE min-heap (closest unexpanded node next)
    //      and a RESULT max-heap capped at ef (worst kept result on top,
    //      evicted when something better appears).
    //
    // ef: the result-heap size, the speed/recall dial. ef = 0 means
    // params().ef_search; it is raised to k if smaller, since a heap of
    // fewer than k entries could not return k results.
    //
    // Returns up to k results as {VectorId, distance}, closest first, ties
    // broken by smaller VectorId (same order as ExactIndex). The results are
    // APPROXIMATE: a true neighbor can be missed if the search never reaches
    // it, which becomes rarer as ef grows. `stats` (optional) receives the
    // work done: hops, nodes visited, distance computations.
    //
    // Throws std::invalid_argument for an invalid query (wrong dimension,
    // NaN/inf, zero vector under cosine). Empty index or k == 0 -> empty.
    std::vector<SearchResult> search(const Vector& query, std::size_t k, std::size_t ef = 0,
                                     SearchStats* stats = nullptr) const;

    // ---- Inspecting the structure --------------------------------------------

    std::size_t size() const noexcept { return nodes_.size(); }
    bool empty() const noexcept { return nodes_.empty(); }
    std::size_t dim() const noexcept { return store_.dim(); }
    Metric metric() const noexcept { return store_.metric(); }
    const HNSWParams& params() const noexcept { return params_; }
    // The stored vectors (read-only), e.g. to read back a vector by id.
    const VectorStore& store() const noexcept { return store_; }

    // Pre-allocates room for `n` nodes (vectors, IDs and node records) when
    // the final size is known, like hnswlib's max_elements. Avoids repeated
    // reallocation during a bulk load, and the up-to-2x spare capacity that
    // growth by doubling leaves behind (about 3 MiB of 11 at 10,000 x 128).
    // Optional: the index still grows on demand past n.
    void reserve(std::size_t n) {
        store_.reserve(n);
        nodes_.reserve(n);
    }

    // Changes the default query breadth used by search() when it is called
    // with ef = 0. Takes effect on the next query; the graph is untouched,
    // so recall can be tuned on a finished index without rebuilding.
    // Throws std::invalid_argument if ef_search == 0.
    void set_ef_search(std::size_t ef_search);

    // Heap memory used by this index, split into vectors, IDs and graph
    // links. Use it to see how M affects memory: the graph component grows
    // linearly with M, the others do not depend on it.
    MemoryUsage memory_usage() const;

    // Highest layer that has any node, or -1 for an empty graph.
    int max_layer() const noexcept { return max_layer_; }

    // Node where searches start: a node whose level == max_layer().
    // std::nullopt for an empty graph.
    std::optional<NodeId> entry_point() const noexcept { return entry_point_; }

    // Level of `node`: it is present on layers 0..level(node).
    // Throws std::out_of_range for an unknown node.
    int level(NodeId node) const;

    // node's adjacency list on `layer`, in insertion order (no copy).
    // Throws std::out_of_range if the node does not exist or does not reach
    // `layer`. The view is invalidated by any change to that list.
    std::span<const NodeId> neighbors(NodeId node, int layer) const;

    // True if the directed edge from -> to exists on `layer`.
    bool has_edge(NodeId from, NodeId to, int layer) const;

    // Neighbor limit on `layer`: M0 on layer 0, M above.
    std::size_t max_degree(int layer) const noexcept {
        return layer == 0 ? m0_ : params_.M;
    }

    // Number of nodes present on `layer` (0 if layer > max_layer()).
    std::size_t layer_size(int layer) const;

    // Number of nodes on `layer` that a search starting at the entry point
    // can reach by following links (breadth-first search). Equals
    // layer_size(layer) when every node on that layer is findable.
    // Returns 0 if the entry point is not on `layer` (or the graph is empty).
    std::size_t reachable_from_entry(int layer = 0) const;

    // How many nodes link TO `node` on `layer`.
    // Throws std::out_of_range if the node is not on that layer.
    std::size_t in_degree(NodeId node, int layer) const;

    // Translation between the caller's VectorId and the graph's NodeId.
    VectorId external_id(NodeId node) const;
    std::optional<NodeId> node_of(VectorId id) const;

    // The stored vector of `node` (no copy). Throws std::out_of_range.
    VectorView vector(NodeId node) const;

    // Distances under metric(), via the shared VectorStore.
    float distance(NodeId a, NodeId b) const;
    float distance(VectorView query, NodeId node) const;

    // One LayerStats per layer, from 0 up to max_layer().
    std::vector<LayerStats> stats() const;

    // Checks every structural invariant and returns a description of each
    // violation found; an empty result means the graph is consistent.
    //   * nodes and stored vectors agree in number;
    //   * every node has exactly level + 1 adjacency lists;
    //   * every edge points at an existing node that reaches that layer;
    //   * no self loops, no duplicate edges, no list longer than max_degree;
    //   * every node's tracked in-degree matches the edges pointing at it;
    //   * max_layer() equals the highest node level, and the entry point
    //     exists and sits on that layer (both unset iff the graph is empty).
    std::vector<std::string> check_invariants() const;

    // Human-readable dump: parameters, entry point, per-layer statistics and
    // the adjacency lists of the first `max_nodes` nodes.
    std::string describe(std::size_t max_nodes = 20) const;

private:
    // One graph node. links[layer] is the adjacency list on that layer, for
    // layer = 0..level, so links.size() == level + 1.
    //
    // A vector of vectors is the clearest representation: each list grows
    // independently and can be inspected directly. Production HNSW
    // libraries pack all lists into fixed-size blocks in one flat array to
    // avoid an allocation per list; we can switch to that later without
    // changing the public interface.
    //
    // in_degree[layer] counts how many OTHER nodes link to this one on that
    // layer. A search can only arrive at a node through an incoming link, so
    // in-degree 0 means "unreachable" (except for the entry point, where
    // searches start). Keeping the count lets pruning refuse to cut a
    // node's last incoming link without scanning the whole graph.
    struct Node {
        int level = 0;
        std::vector<std::vector<NodeId>> links;
        std::vector<std::uint32_t> in_degree;
    };

    // Throws std::out_of_range unless `node` exists and reaches `layer`.
    // `context` names the caller in the message.
    void require_on_layer(NodeId node, int layer, const char* context) const;

    // Shared implementation of both add_node() overloads.
    NodeId add_node_at_level(VectorId id, const Vector& v, int level);

    // Greedy walk on one layer from `start` (no checks, no path recorded):
    // the internal form of greedy_search() used for the descent through the
    // upper layers. Returns the local minimum and its distance.
    Candidate greedy_closest(VectorView query, Candidate start, int layer,
                             SearchStats* stats) const;

    // Greedy descent: from `start` on `from_layer`, walk greedily on every
    // layer down to and including `to_layer`, each layer starting where the
    // one above stopped. Returns the node reached on `to_layer`.
    Candidate descend(VectorView query, Candidate start, int from_layer, int to_layer,
                      SearchStats* stats) const;

    // Chooses a new node's neighbors on one layer from beam-search results:
    // select_neighbors() for diversity, then the closest leftovers up to M.
    std::vector<NodeId> choose_neighbors(std::span<const Candidate> candidates) const;

    // search_layer() on an already-validated query (no checks).
    std::vector<Candidate> search_layer_unchecked(VectorView query,
                                                  std::span<const NodeId> entry_points,
                                                  std::size_t ef, int layer,
                                                  SearchStats* stats) const;

    // Appends `added` to node's list on `layer`; if that overflows
    // max_degree(layer), re-selects the list with select_neighbors() over
    // all its links (distances measured from `node`), refills free slots
    // with the closest discarded links, and protects last incoming links.
    void link_and_prune(NodeId node, NodeId added, int layer);

    // Replaces node's list on `layer` with `list`, keeping every target's
    // in_degree in step. The single place links are rewritten in bulk.
    void replace_links(NodeId node, int layer, std::vector<NodeId> list);

    // "Has this node been seen in the current search?" in O(1), reset in
    // O(1). Each search bumps `epoch`; a node counts as visited only if its
    // tag equals the current epoch, so nothing has to be cleared between
    // searches. Tags are only cleared when the 32-bit epoch wraps around.
    //
    // Each search needs its own: two searches sharing one would overwrite
    // each other's tags (and, as the index grows, one could resize the tag
    // array while the other reads it: a crash). See VisitedPool.
    class VisitedSet {
    public:
        void start(std::size_t node_count);   // begin a new search
        bool test_and_set(NodeId node);       // true if already visited
    private:
        std::vector<std::uint32_t> tags_;
        std::uint32_t epoch_ = 0;
    };

    // A pool of VisitedSets, so CONCURRENT SEARCHES on one index are safe:
    // every search borrows a set for its duration and returns it after, and
    // a set is never used by two searches at once. Sets are reused rather
    // than allocated per search (allocating and zeroing a tag per node would
    // cost more than the search). The pool grows to the number of searches
    // that ever ran at the same time. This is the same idea as hnswlib's
    // VisitedListPool.
    //
    // Searches are const, so the pool is `mutable`; its mutex makes borrowing
    // and returning thread-safe. Copying an index gives the copy an empty
    // pool (scratch space is not part of an index's value).
    class VisitedPool {
    public:
        VisitedPool() = default;
        VisitedPool(const VisitedPool&) {}
        VisitedPool& operator=(const VisitedPool&) { return *this; }

        // A borrowed set, returned to the pool when the lease goes out of scope.
        class Lease {
        public:
            Lease(const VisitedPool& pool, std::unique_ptr<VisitedSet> set)
                : pool_(pool), set_(std::move(set)) {}
            ~Lease() { pool_.release(std::move(set_)); }
            Lease(const Lease&) = delete;
            Lease& operator=(const Lease&) = delete;
            VisitedSet& operator*() const { return *set_; }
            VisitedSet* operator->() const { return set_.get(); }
        private:
            const VisitedPool& pool_;
            std::unique_ptr<VisitedSet> set_;
        };

        Lease acquire() const;  // a free set, or a new one if none is free

    private:
        void release(std::unique_ptr<VisitedSet> set) const noexcept;
        mutable std::mutex mutex_;
        mutable std::vector<std::unique_ptr<VisitedSet>> free_;
    };

    HNSWParams params_;
    std::size_t m0_;                      // resolved layer-0 limit (M0 or 2 * M)
    double level_mult_;                   // mL = 1 / ln(M)
    float alpha_;                         // pruning slack actually used (1 for inner product)
    VectorStore store_;                   // vectors + VectorId <-> NodeId
    std::vector<Node> nodes_;             // indexed by NodeId
    std::optional<NodeId> entry_point_;   // unset iff empty
    int max_layer_ = -1;                  // -1 iff empty
    std::mt19937_64 rng_;                 // level generator, seeded
    VisitedPool visited_pool_;            // per-search scratch; makes concurrent searches safe
};

}  // namespace vecdb
