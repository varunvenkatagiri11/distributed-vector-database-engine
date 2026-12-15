// =============================================================================
// hnsw_index.cpp: implementation of HNSWIndex (see hnsw_index.h)
// =============================================================================
//
// PURPOSE
//   Builds and searches the HNSW graph. Sections, in order:
//     helpers             ranking rule, heap comparators, list refill,
//                         parameter checks
//     construction        constructor, random_level(), add_node()
//     edges               add_edge(), connect(), set_neighbors()
//     visited set         O(1)-reset "seen in this search?" scratch space
//     single-layer search greedy_search(), search_layer() (best-first beam)
//     neighbor selection  select_neighbors() (the HNSW pruning heuristic)
//     single-layer insert link_and_prune(), insert_single_layer() (NSW)
//     hierarchical HNSW   greedy descent, insert(), search()
//     inspection          stats(), reachability, check_invariants(), describe()
//
// CONVENTIONS
//   * NodeId == the vector's row in the VectorStore.
//   * Candidates are ranked by (distance, NodeId) everywhere, so every search
//     and every build is deterministic.
//   * Public functions validate their inputs; *_unchecked and private helpers
//     assume valid inputs and are used on hot paths.

#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace vecdb {

namespace {

const char* metric_name(Metric m) {
    switch (m) {
        case Metric::L2: return "L2";
        case Metric::InnerProduct: return "InnerProduct";
        case Metric::Cosine: return "Cosine";
    }
    return "?";
}

// Ranking rule for candidates everywhere in the graph code: smaller
// distance first, ties broken by smaller NodeId. A strict total order (node
// ids are unique, distances are never NaN because inputs are validated), so
// searches are fully deterministic.
bool closer(const Candidate& a, const Candidate& b) noexcept {
    if (a.distance != b.distance) return a.distance < b.distance;
    return a.node < b.node;
}

// "Keep pruned connections" (an option in the HNSW paper): the selection
// heuristic often keeps fewer than `m` links. Refill the free slots with the
// closest candidates it discarded, in distance order.
//
// Why: a node is only findable while some other node links TO it. With
// short, heuristic-only lists we observed nodes stranded with no incoming
// link at all (2-3 of 4,000 with M = 8): a new node that got a single
// outgoing link and lost that one back link to pruning, or a node whose last
// incoming link was pruned away later. Full lists give every node more
// chances to be linked back and keep more redundant paths.
//
// TIES: among candidates at exactly the same distance, the most recently
// inserted (highest NodeId) is taken first. This matters for EXACT
// DUPLICATES, where many candidates sit at the same distance. Taking the
// oldest copies first made every list point at the same old copies, whose
// lists were then full of copies that nobody else linked to, so pruning had
// no safe link to drop and new copies ended up with no incoming link at
// all. Newest-first makes copies form a chain instead: lists point at the
// newest copies, and each copy's own list points back at older ones.
void fill_to(std::vector<NodeId>& kept, std::span<const Candidate> sorted, std::size_t m) {
    for (std::size_t i = 0; i < sorted.size() && kept.size() < m;) {
        // [i, j) = a run of candidates at exactly the same distance, sorted
        // by ascending NodeId; walk it backwards (newest first).
        std::size_t j = i + 1;
        while (j < sorted.size() && sorted[j].distance == sorted[i].distance) ++j;
        for (std::size_t t = j; t-- > i && kept.size() < m;) {
            const NodeId n = sorted[t].node;
            if (std::find(kept.begin(), kept.end(), n) == kept.end()) kept.push_back(n);
        }
        i = j;
    }
}

// std::priority_queue puts the element that is "largest" under its
// comparator on top. These two comparators give the two heaps beam search
// needs:
struct FartherOnTop {  // max-heap: top() = WORST of the kept results
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        return closer(a, b);
    }
};
struct CloserOnTop {   // min-heap: top() = BEST unexpanded candidate
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        return closer(b, a);
    }
};

// Resolves and checks the parameters before any member is built from them.
HNSWParams checked(HNSWParams p) {
    if (p.M < 2) {
        // M = 1 would make mL = 1 / ln(1) infinite, and a graph where every
        // node has one neighbor is a linked list, not a navigable graph.
        throw std::invalid_argument("HNSWIndex: M must be at least 2");
    }
    if (p.M0 != 0 && p.M0 < p.M) {
        throw std::invalid_argument("HNSWIndex: M0 must be 0 (auto) or at least M");
    }
    if (p.max_level < 0 || p.max_level > 31) {
        throw std::invalid_argument("HNSWIndex: max_level must be in [0, 31]");
    }
    // A beam of width 0 holds nothing: insert could link nothing and search
    // could return nothing. (Values from 1 up to M are fine for
    // ef_construction: insert raises them to M.)
    if (p.ef_construction == 0) {
        throw std::invalid_argument("HNSWIndex: ef_construction must be at least 1");
    }
    if (p.ef_search == 0) {
        throw std::invalid_argument("HNSWIndex: ef_search must be at least 1");
    }
    // Below 1 the rule would drop links even when no kept neighbor is closer;
    // NaN would make every comparison false.
    if (!(p.prune_alpha >= 1.0)) {
        throw std::invalid_argument("HNSWIndex: prune_alpha must be at least 1");
    }
    return p;
}

}  // namespace

HNSWIndex::HNSWIndex(HNSWParams params)
    : params_(checked(params)),
      m0_(params_.M0 != 0 ? params_.M0 : 2 * params_.M),
      level_mult_(1.0 / std::log(static_cast<double>(params_.M))),
      // Inner-product distances can be negative, where scaling by alpha
      // would flip the comparison's meaning, so the paper's rule is used.
      alpha_(params_.metric == Metric::InnerProduct ? 1.0f
                                                    : static_cast<float>(params_.prune_alpha)),
      store_(params_.dim, params_.metric),  // throws if dim == 0
      rng_(params_.seed) {}

// =============================================================================
// Building the structure
// =============================================================================

int HNSWIndex::random_level() {
    // Uniform draw in [0, 1); 1 - x moves it to (0, 1] so the logarithm is
    // always finite (ln(0) would be -inf). uniform01() is used instead of
    // std::uniform_real_distribution because the latter's output is
    // implementation-defined: the same seed gave different levels, and so
    // different graphs, on Linux and macOS (see portable_random.h).
    const double u = 1.0 - uniform01(rng_);
    const double level = std::floor(-std::log(u) * level_mult_);
    return static_cast<int>(std::min(level, static_cast<double>(params_.max_level)));
}

NodeId HNSWIndex::add_node(VectorId id, const Vector& v) {
    // Validate the vector BEFORE drawing a level: a rejected insert must not
    // advance the random generator, or it would change the levels of every
    // later node and make graphs depend on failed calls.
    store_.validate(v, "HNSWIndex::add_node");
    if (store_.contains(id)) {
        throw std::invalid_argument("HNSWIndex::add_node: duplicate id " + std::to_string(id));
    }
    return add_node_at_level(id, v, random_level());
}

NodeId HNSWIndex::add_node(VectorId id, const Vector& v, int level) {
    if (level < 0 || level > params_.max_level) {
        throw std::invalid_argument("HNSWIndex::add_node: level " + std::to_string(level) +
                                    " outside [0, " + std::to_string(params_.max_level) + "]");
    }
    return add_node_at_level(id, v, level);
}

NodeId HNSWIndex::add_node_at_level(VectorId id, const Vector& v, int level) {
    if (nodes_.size() >= std::numeric_limits<NodeId>::max()) {
        throw std::length_error("HNSWIndex::add_node: NodeId space exhausted");
    }

    // ---- 1. Allocate everything that can fail, without changing state. ----
    // The new node's (empty) adjacency lists, one per layer 0..level.
    Node node;
    node.level = level;
    node.links.resize(static_cast<std::size_t>(level) + 1);
    node.in_degree.assign(static_cast<std::size_t>(level) + 1, 0);
    // Room for the node in nodes_, so the push_back below cannot reallocate
    // (and therefore cannot throw). Doubling keeps appends amortized O(1).
    if (nodes_.size() == nodes_.capacity()) {
        nodes_.reserve(std::max<std::size_t>(16, nodes_.capacity() * 2));
    }

    // ---- 2. Store the vector. ------------------------------------------------
    // VectorStore validates and has the strong guarantee: if it throws,
    // nothing has been modified anywhere yet.
    const auto row = store_.insert(id, v, "HNSWIndex::add_node");

    // ---- 3. Commit the node. Nothing below can throw. -------------------------
    // Rows and NodeIds stay in lock-step: the vector just stored at row r
    // belongs to node r.
    const auto node_id = static_cast<NodeId>(row);
    nodes_.push_back(std::move(node));  // capacity reserved; moving a Node is noexcept

    // A node above the current top layer becomes the new entry point: a
    // search must start on the highest layer to use its long-range links.
    // Ties keep the existing entry point, which is the standard HNSW rule.
    if (!entry_point_ || level > max_layer_) {
        entry_point_ = node_id;
        max_layer_ = level;
    }
    return node_id;
}

void HNSWIndex::require_on_layer(NodeId node, int layer, const char* context) const {
    if (node >= nodes_.size()) {
        throw std::out_of_range(std::string(context) + ": unknown node " + std::to_string(node));
    }
    if (layer < 0 || layer > nodes_[node].level) {
        throw std::out_of_range(std::string(context) + ": node " + std::to_string(node) +
                                " (level " + std::to_string(nodes_[node].level) +
                                ") is not on layer " + std::to_string(layer));
    }
}

void HNSWIndex::add_edge(NodeId from, NodeId to, int layer) {
    // ---- Validate everything first, so a rejected edge changes nothing. ----
    require_on_layer(from, layer, "HNSWIndex::add_edge (from)");
    require_on_layer(to, layer, "HNSWIndex::add_edge (to)");
    if (from == to) {
        throw std::invalid_argument("HNSWIndex::add_edge: self loop on node " +
                                    std::to_string(from));
    }
    auto& list = nodes_[from].links[static_cast<std::size_t>(layer)];
    if (std::find(list.begin(), list.end(), to) != list.end()) {
        throw std::invalid_argument("HNSWIndex::add_edge: edge " + std::to_string(from) +
                                    " -> " + std::to_string(to) + " already exists on layer " +
                                    std::to_string(layer));
    }
    if (list.size() >= max_degree(layer)) {
        // The insertion algorithm never hits this: it prunes with
        // set_neighbors() instead. Hitting it means a caller bug.
        throw std::length_error("HNSWIndex::add_edge: node " + std::to_string(from) +
                                " already has the maximum " + std::to_string(max_degree(layer)) +
                                " neighbors on layer " + std::to_string(layer));
    }
    list.push_back(to);  // strong guarantee: push_back either succeeds or changes nothing
    ++nodes_[to].in_degree[static_cast<std::size_t>(layer)];
}

void HNSWIndex::connect(NodeId a, NodeId b, int layer) {
    // Run all the checks for both directions before adding either edge, so
    // the graph never ends up with only one half of a requested connection.
    require_on_layer(a, layer, "HNSWIndex::connect");
    require_on_layer(b, layer, "HNSWIndex::connect");
    if (a == b) {
        throw std::invalid_argument("HNSWIndex::connect: self loop on node " + std::to_string(a));
    }
    auto& la = nodes_[a].links[static_cast<std::size_t>(layer)];
    auto& lb = nodes_[b].links[static_cast<std::size_t>(layer)];
    if (std::find(la.begin(), la.end(), b) != la.end() ||
        std::find(lb.begin(), lb.end(), a) != lb.end()) {
        throw std::invalid_argument("HNSWIndex::connect: nodes " + std::to_string(a) + " and " +
                                    std::to_string(b) + " are already linked on layer " +
                                    std::to_string(layer));
    }
    if (la.size() >= max_degree(layer) || lb.size() >= max_degree(layer)) {
        throw std::length_error("HNSWIndex::connect: a node is already at max degree " +
                                std::to_string(max_degree(layer)) + " on layer " +
                                std::to_string(layer));
    }
    // Reserve first so the two push_backs cannot fail between them.
    la.reserve(la.size() + 1);
    lb.reserve(lb.size() + 1);
    la.push_back(b);
    lb.push_back(a);
    ++nodes_[b].in_degree[static_cast<std::size_t>(layer)];
    ++nodes_[a].in_degree[static_cast<std::size_t>(layer)];
}

void HNSWIndex::set_neighbors(NodeId node, int layer, std::vector<NodeId> neighbors) {
    require_on_layer(node, layer, "HNSWIndex::set_neighbors");
    if (neighbors.size() > max_degree(layer)) {
        throw std::length_error("HNSWIndex::set_neighbors: " + std::to_string(neighbors.size()) +
                                " neighbors exceeds max degree " +
                                std::to_string(max_degree(layer)) + " on layer " +
                                std::to_string(layer));
    }
    std::unordered_set<NodeId> seen;
    for (NodeId n : neighbors) {
        require_on_layer(n, layer, "HNSWIndex::set_neighbors (neighbor)");
        if (n == node) {
            throw std::invalid_argument("HNSWIndex::set_neighbors: self loop on node " +
                                        std::to_string(node));
        }
        if (!seen.insert(n).second) {
            throw std::invalid_argument("HNSWIndex::set_neighbors: duplicate neighbor " +
                                        std::to_string(n));
        }
    }
    replace_links(node, layer, std::move(neighbors));
}

// =============================================================================
// Visited set
// =============================================================================

void HNSWIndex::VisitedSet::start(std::size_t node_count) {
    if (tags_.size() < node_count) tags_.resize(node_count, 0);  // new nodes: unvisited
    if (++epoch_ == 0) {
        // The 32-bit epoch wrapped (after ~4 billion searches): old tags
        // could now collide with new epochs, so clear them once.
        std::fill(tags_.begin(), tags_.end(), 0);
        epoch_ = 1;
    }
}

bool HNSWIndex::VisitedSet::test_and_set(NodeId node) {
    if (tags_[node] == epoch_) return true;
    tags_[node] = epoch_;
    return false;
}

HNSWIndex::VisitedPool::Lease HNSWIndex::VisitedPool::acquire() const {
    std::unique_ptr<VisitedSet> set;
    {
        std::lock_guard lock(mutex_);
        if (!free_.empty()) {
            set = std::move(free_.back());
            free_.pop_back();
        }
    }
    // None free: another search holds every set. Allocate outside the lock.
    if (!set) set = std::make_unique<VisitedSet>();
    return Lease(*this, std::move(set));
}

void HNSWIndex::VisitedPool::release(std::unique_ptr<VisitedSet> set) const noexcept {
    // Called from ~Lease, so it must not throw. If keeping the set fails
    // (out of memory growing free_), just let it be freed: the pool only
    // exists to avoid reallocations, it is never needed for correctness.
    try {
        std::lock_guard lock(mutex_);
        free_.push_back(std::move(set));
    } catch (...) {
    }
}

// =============================================================================
// Single-layer search
// =============================================================================

GreedyResult HNSWIndex::greedy_search(const Vector& query, NodeId entry, int layer) const {
    store_.validate(query, "HNSWIndex::greedy_search");
    require_on_layer(entry, layer, "HNSWIndex::greedy_search");
    const VectorView q(query);

    // Borrow a private visited set for this search (see VisitedPool).
    const auto visited = visited_pool_.acquire();
    visited->start(nodes_.size());
    visited->test_and_set(entry);

    GreedyResult result{entry, store_.distance(q, entry), {entry}, {}};
    result.stats.visited = 1;
    result.stats.distance_computations = 1;

    while (true) {
        // Look at every not-yet-seen neighbor of the current node and
        // remember the closest one that beats the current node.
        NodeId best = result.node;
        float best_distance = result.distance;
        for (NodeId neighbor : nodes_[result.node].links[static_cast<std::size_t>(layer)]) {
            if (visited->test_and_set(neighbor)) continue;  // distance already known
            ++result.stats.visited;
            ++result.stats.distance_computations;
            const float d = store_.distance(q, neighbor);
            // Move only on a STRICT improvement: with "<=" two equidistant
            // nodes could hand the walk back and forth. Among equally good
            // improvements, the smaller NodeId wins (deterministic).
            if (d < best_distance || (d == best_distance && best != result.node && neighbor < best)) {
                best = neighbor;
                best_distance = d;
            }
        }
        if (best == result.node) break;  // no neighbor is closer: local minimum

        result.node = best;
        result.distance = best_distance;
        result.path.push_back(best);
        ++result.stats.hops;
    }
    return result;
}

std::vector<Candidate> HNSWIndex::search_layer(const Vector& query,
                                               std::span<const NodeId> entry_points,
                                               std::size_t ef, int layer,
                                               SearchStats* stats) const {
    store_.validate(query, "HNSWIndex::search_layer");
    if (entry_points.empty()) {
        throw std::invalid_argument("HNSWIndex::search_layer: no entry points");
    }
    if (ef == 0) throw std::invalid_argument("HNSWIndex::search_layer: ef must be >= 1");
    for (NodeId ep : entry_points) require_on_layer(ep, layer, "HNSWIndex::search_layer");
    return search_layer_unchecked(query, entry_points, ef, layer, stats);
}

std::vector<Candidate> HNSWIndex::search_layer_unchecked(VectorView query,
                                                         std::span<const NodeId> entry_points,
                                                         std::size_t ef, int layer,
                                                         SearchStats* stats) const {
    // BOUNDED BEST-FIRST SEARCH on one layer (Algorithm 2 of the HNSW paper).
    //
    // "Best-first": always expand the closest node not yet expanded, the way
    //  Dijkstra expands the nearest unsettled vertex.
    // "Bounded": only the `ef` closest nodes found so far are kept, and the
    //  search stops as soon as no remaining node can improve them, so the
    //  cost depends on ef and the graph's local structure, not on its size.
    SearchStats local;
    SearchStats& st = stats ? *stats : local;
    // Borrow a private visited set for this search (see VisitedPool).
    const auto visited = visited_pool_.acquire();
    visited->start(nodes_.size());

    // Two heaps, holding Candidates {node, distance to query}:
    //
    //   CANDIDATE HEAP (min-heap): nodes discovered but not yet expanded.
    //     top() = the CLOSEST one, i.e. what to expand next.
    //
    //   RESULT HEAP (max-heap, at most ef entries): the ef closest nodes found
    //     so far. top() = the WORST of them, i.e. the bar a new node must
    //     clear to get in, and the entry evicted when one does. Same bounded
    //     max-heap idea as ExactIndex::search(), fed by graph neighbors
    //     instead of a full scan.
    //
    // Every node in the candidate heap was also admitted to the result heap
    // when it was discovered; nodes that can't beat the results never enter
    // either heap.
    std::priority_queue<Candidate, std::vector<Candidate>, CloserOnTop> candidates;
    std::priority_queue<Candidate, std::vector<Candidate>, FartherOnTop> results;

    // Seed both heaps with the entry points (e.g. where the greedy descent
    // through the upper layers landed).
    for (NodeId ep : entry_points) {
        if (visited->test_and_set(ep)) continue;  // duplicate entry point
        const Candidate c{ep, store_.distance(query, ep)};
        ++st.visited;
        ++st.distance_computations;
        candidates.push(c);
        results.push(c);
        if (results.size() > ef) results.pop();  // keep only the ef best
    }

    while (!candidates.empty()) {
        // Take the closest unexpanded node.
        const Candidate current = candidates.top();
        candidates.pop();

        // STOPPING RULE: `current` is the closest node left to expand. If the
        // result set is full and even `current` ranks behind its worst entry,
        // then every remaining candidate does too, and anything they lead to
        // would be reached through a node that is already too far. Nothing
        // left can improve the results: stop.
        if (results.size() >= ef && closer(results.top(), current)) break;
        ++st.hops;

        // Expand: measure every unvisited neighbor on this layer.
        for (NodeId neighbor : nodes_[current.node].links[static_cast<std::size_t>(layer)]) {
            if (visited->test_and_set(neighbor)) continue;  // each node measured once
            ++st.visited;
            ++st.distance_computations;
            const Candidate c{neighbor, store_.distance(query, neighbor)};

            // ADMISSION: keep the neighbor if the results have room, or if it
            // beats the current worst result. Admitted nodes also become
            // candidates, because their own neighbors may be closer still.
            if (results.size() < ef || closer(c, results.top())) {
                candidates.push(c);
                results.push(c);
                if (results.size() > ef) results.pop();  // evict the worst
            }
        }
    }

    // Drain the result max-heap (worst first) into the array back to front,
    // so the output is sorted closest-first.
    std::vector<Candidate> sorted(results.size());
    for (std::size_t i = sorted.size(); i-- > 0;) {
        sorted[i] = results.top();
        results.pop();
    }
    return sorted;
}

std::vector<NodeId> HNSWIndex::select_neighbors(std::span<const Candidate> candidates,
                                                std::size_t m) const {
    std::vector<NodeId> selected;
    selected.reserve(std::min(m, candidates.size()));

    for (const Candidate& c : candidates) {  // closest to the base node first
        if (selected.size() >= m) break;

        // Keep c only if no already-selected neighbor is closer to c than the
        // base node is. If some selected neighbor s IS closer, c lies "behind"
        // s as seen from the base: a search reaches c through s anyway, so a
        // direct link would be a redundant short-cut in a direction we
        // already cover. Rejecting it leaves the slot for a link pointing
        // somewhere new.
        //
        // EXACT DUPLICATES need one extra rule: c is also covered when it
        // is an identical copy of an already-selected s (d(c, s) == 0).
        // Without it, a copy of the BASE node (c.distance == 0) can never
        // satisfy d(c, s) < 0, so a node with many identical copies filled
        // its whole list with them, and each group of copies became an
        // island no search could leave (we measured 50 of 1,000 nodes
        // reachable with 50 copies of each vector). With it, one copy
        // represents the group and the other slots point elsewhere.
        // (Using <= instead would be wrong: a selected copy of the base is
        // exactly as far from every candidate as the base is, so it would
        // "cover" everything.)
        //
        // SLACK FACTOR (params_.prune_alpha): the comparison is
        // alpha * d(c, s) < d(c, base), so s must be CLEARLY closer to c,
        // not just marginally. With alpha = 1, a link to a far-away cluster
        // was dropped whenever any local neighbor happened to be a hair
        // closer to it, and clusters drifted apart (see HNSWParams).
        bool covered = false;
        for (NodeId s : selected) {
            const float d_cs = store_.distance(c.node, s);
            if (alpha_ * d_cs < c.distance || d_cs == 0.f) {
                covered = true;
                break;
            }
        }
        if (!covered) selected.push_back(c.node);
    }
    return selected;
}

// =============================================================================
// Single-layer insertion
// =============================================================================

void HNSWIndex::replace_links(NodeId node, int layer, std::vector<NodeId> list) {
    const auto l = static_cast<std::size_t>(layer);
    for (NodeId old : nodes_[node].links[l]) --nodes_[old].in_degree[l];
    for (NodeId now : list) ++nodes_[now].in_degree[l];
    nodes_[node].links[l] = std::move(list);  // move-assign: cannot throw
}

void HNSWIndex::link_and_prune(NodeId node, NodeId added, int layer) {
    const auto l = static_cast<std::size_t>(layer);
    auto& list = nodes_[node].links[l];
    if (std::find(list.begin(), list.end(), added) != list.end()) return;

    if (list.size() < max_degree(layer)) {
        list.push_back(added);  // room left: just link
        ++nodes_[added].in_degree[l];
        return;
    }

    // The list is full. Pool its current links with the new one, measure
    // every one from `node`, and let the selection heuristic choose which
    // max_degree(layer) links survive. The new node may or may not be among
    // them; dropped nodes stay reachable through the links that cover them.
    std::vector<Candidate> pool;
    pool.reserve(list.size() + 1);
    for (NodeId n : list) pool.push_back({n, store_.distance(node, n)});
    pool.push_back({added, store_.distance(node, added)});
    std::sort(pool.begin(), pool.end(), closer);
    std::vector<NodeId> kept = select_neighbors(pool, max_degree(layer));
    fill_to(kept, pool, max_degree(layer));  // see fill_to()

    // The pool held max_degree + 1 nodes and `kept` is now full, so exactly
    // ONE node is being dropped. Would that cut its last incoming link?
    //   * an existing neighbor loses one incoming link (this one);
    //   * `added` was never linked from here, so it loses nothing, but if
    //     nobody else links to it yet, dropping it leaves it unreachable.
    auto incoming_after_drop = [&](NodeId n) {
        const std::uint32_t in = nodes_[n].in_degree[l];
        return n == added ? in : in - 1;
    };
    NodeId dropped = added;
    for (const Candidate& c : pool) {
        if (std::find(kept.begin(), kept.end(), c.node) == kept.end()) dropped = c.node;
    }
    if (incoming_after_drop(dropped) == 0) {
        // Keep the endangered link and instead drop the FARTHEST kept link
        // whose target has another way in. Pool is sorted closest-first, so
        // scan it backwards. If every kept target is also on its last link
        // (very rare), there is no safe choice and the original drop stands.
        for (auto it = pool.rbegin(); it != pool.rend(); ++it) {
            auto pos = std::find(kept.begin(), kept.end(), it->node);
            if (pos != kept.end() && incoming_after_drop(it->node) > 0) {
                *pos = dropped;
                break;
            }
        }
    }
    replace_links(node, layer, std::move(kept));
}

NodeId HNSWIndex::insert_single_layer(VectorId id, const Vector& v) {
    // Validate first: everything below assumes a usable vector and a free ID,
    // and a rejected insert must leave the graph untouched.
    store_.validate(v, "HNSWIndex::insert_single_layer");
    if (store_.contains(id)) {
        throw std::invalid_argument("HNSWIndex::insert_single_layer: duplicate id " +
                                    std::to_string(id));
    }

    // The first node has nobody to connect to; it simply becomes the entry point.
    if (empty()) return add_node_at_level(id, v, 0);

    // ---- 1. Find candidate neighbors ------------------------------------------
    // Beam-search layer 0 from the entry point BEFORE adding the node, so the
    // search can never return the new node itself. ef_construction controls
    // how many candidates are considered: more candidates = better
    // neighbors = better recall later, at the cost of slower inserts.
    const NodeId entry = *entry_point_;
    const std::size_t ef = std::max(params_.ef_construction, params_.M);
    const std::vector<Candidate> candidates =
        search_layer_unchecked(v, std::span<const NodeId>(&entry, 1), ef, 0, nullptr);

    // ---- 2. Choose M neighbors from them -----------------------------------------
    std::vector<NodeId> neighbors = choose_neighbors(candidates);

    // ---- 3. Add the node and its outgoing links ----------------------------------
    const NodeId node = add_node_at_level(id, v, 0);
    replace_links(node, 0, std::move(neighbors));  // M <= M0, always fits

    // ---- 4. Back links, pruning any list that overflows ----------------------------
    // Without these the new node could be found from nowhere: searches only
    // follow outgoing links.
    for (NodeId n : nodes_[node].links[0]) link_and_prune(n, node, 0);
    return node;
}

std::vector<SearchResult> HNSWIndex::search_single_layer(const Vector& query, std::size_t k,
                                                         std::size_t ef,
                                                         SearchStats* stats) const {
    store_.validate(query, "HNSWIndex::search_single_layer");
    if (k == 0 || empty()) return {};

    // A beam narrower than k could not return k results.
    ef = std::max(ef != 0 ? ef : params_.ef_search, k);
    const NodeId entry = *entry_point_;
    const auto found =
        search_layer_unchecked(query, std::span<const NodeId>(&entry, 1), ef, 0, stats);

    // Convert to caller IDs and rank like ExactIndex, by (distance, VectorId),
    // so results from the two indexes can be compared directly.
    std::vector<SearchResult> results;
    results.reserve(found.size());
    for (const Candidate& c : found) results.push_back({store_.id_at(c.node), c.distance});
    std::sort(results.begin(), results.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
    });
    if (results.size() > k) results.resize(k);
    return results;
}

std::vector<NodeId> HNSWIndex::choose_neighbors(std::span<const Candidate> candidates) const {
    // Diverse neighbors first (heuristic), then the closest of the rest to
    // fill up to M: each outgoing link is one more chance to be linked back.
    // A new node gets M links on EVERY layer (the paper's choice); only the
    // pruning limit differs by layer (M0 on layer 0, M above).
    std::vector<NodeId> neighbors = select_neighbors(candidates, params_.M);
    fill_to(neighbors, candidates, params_.M);
    return neighbors;
}

// =============================================================================
// Hierarchical (multi-layer) HNSW
// =============================================================================

Candidate HNSWIndex::greedy_closest(VectorView query, Candidate start, int layer,
                                    SearchStats* stats) const {
    // Same walk as greedy_search(), without validation or a recorded path.
    // On the sparse upper layers every node has at most M links, so this
    // costs a handful of distance computations per layer.
    //
    // No visited set is needed here: the current distance strictly
    // decreases with every move, so the walk can never return to a node,
    // and re-measuring a neighbor shared by two consecutive nodes is cheaper
    // than resetting a visited set for every layer.
    Candidate current = start;
    const auto l = static_cast<std::size_t>(layer);
    for (bool moved = true; moved;) {
        moved = false;
        for (NodeId neighbor : nodes_[current.node].links[l]) {
            const Candidate c{neighbor, store_.distance(query, neighbor)};
            if (stats) ++stats->distance_computations;
            if (closer(c, current)) {
                current = c;
                moved = true;
            }
        }
        if (moved && stats) ++stats->hops;
    }
    return current;
}

Candidate HNSWIndex::descend(VectorView query, Candidate start, int from_layer, int to_layer,
                             SearchStats* stats) const {
    // The "express train" part of HNSW. Each upper layer has ~1/M as many
    // nodes as the one below, so its links span ~M times the distance:
    // a few greedy hops per layer bring us close to the query, and the end
    // point on one layer is the starting point on the next (every node on a
    // layer is also on all layers below it).
    Candidate current = start;
    for (int layer = from_layer; layer >= to_layer; --layer) {
        current = greedy_closest(query, current, layer, stats);
    }
    return current;
}

void HNSWIndex::validate_insert(VectorId id, const Vector& v) const {
    store_.validate(v, "HNSWIndex::insert");
    if (store_.contains(id)) {
        throw std::invalid_argument("HNSWIndex::insert: duplicate id " + std::to_string(id));
    }
    if (nodes_.size() >= std::numeric_limits<NodeId>::max()) {
        throw std::length_error("HNSWIndex::insert: NodeId space exhausted");
    }
}

NodeId HNSWIndex::insert(VectorId id, const Vector& v) {
    // ---- 0. Validate, before anything else ------------------------------------
    // In particular before drawing the level: a rejected insert must not
    // advance the random generator.
    validate_insert(id, v);

    // ---- 1. Randomized level assignment ---------------------------------------
    const int level = random_level();

    // First node: nothing to link to. It becomes the entry point, and the
    // graph's top layer is its level.
    if (empty()) return add_node_at_level(id, v, level);

    // ---- 2. Greedy descent through the layers above `level` ------------------
    // Start at the entry point (the only node guaranteed to be on the top
    // layer) and walk down to layer level + 1. If level >= max_layer_ there
    // are no such layers and we start linking right away from the entry point.
    const VectorView q(v);
    const int top = max_layer_;
    Candidate entry{*entry_point_, store_.distance(q, *entry_point_)};
    if (top > level) entry = descend(q, entry, top, level + 1, nullptr);

    // ---- 3. Find neighbors on every layer the node will share with the graph -
    // Layers min(level, top) .. 0, top-down. All searching happens BEFORE the
    // node is added, so no search can return the new node itself.
    //
    // Each layer's beam search starts from ALL candidates found on the layer
    // above (not just the best one), which gives the denser layer below a
    // wide, well-placed starting set.
    const int link_top = std::min(level, top);
    std::vector<std::vector<NodeId>> neighbors_per_layer(static_cast<std::size_t>(link_top) + 1);
    std::vector<NodeId> entry_points{entry.node};
    const std::size_t ef = std::max(params_.ef_construction, params_.M);
    for (int layer = link_top; layer >= 0; --layer) {
        const std::vector<Candidate> candidates =
            search_layer_unchecked(q, entry_points, ef, layer, nullptr);
        neighbors_per_layer[static_cast<std::size_t>(layer)] = choose_neighbors(candidates);

        entry_points.clear();
        for (const Candidate& c : candidates) entry_points.push_back(c.node);
    }

    // ---- 4. Add the node (this also updates the entry point) -----------------
    // add_node_at_level() makes the new node the entry point when its level
    // is above the current top layer: future searches must start on the
    // highest layer to benefit from its long links. Layers above `top` hold
    // only this node, so its lists there stay empty.
    const NodeId node = add_node_at_level(id, v, level);

    // ---- 5. Link both ways on each shared layer, pruning overflowing lists ----
    for (int layer = link_top; layer >= 0; --layer) {
        auto& chosen = neighbors_per_layer[static_cast<std::size_t>(layer)];
        replace_links(node, layer, std::move(chosen));
        for (NodeId n : nodes_[node].links[static_cast<std::size_t>(layer)]) {
            link_and_prune(n, node, layer);  // degree limit: M0 on layer 0, M above
        }
    }
    return node;
}

std::vector<SearchResult> HNSWIndex::search(const Vector& query, std::size_t k, std::size_t ef,
                                            SearchStats* stats) const {
    store_.validate(query, "HNSWIndex::search");
    if (k == 0 || empty()) return {};
    const VectorView q(query);

    // ---- 1. Greedy descent from the top layer down to layer 1 ------------------
    // Cheap: a few hops per layer on sparse graphs, landing near the query.
    Candidate entry{*entry_point_, store_.distance(q, *entry_point_)};
    if (stats) ++stats->distance_computations;
    if (max_layer_ >= 1) entry = descend(q, entry, max_layer_, 1, stats);

    // ---- 2. Beam search on layer 0 ------------------------------------------------
    // Layer 0 holds every node; the beam of width ef around the descent's
    // landing point finds the actual nearest neighbors.
    ef = std::max(ef != 0 ? ef : params_.ef_search, k);
    const auto found =
        search_layer_unchecked(q, std::span<const NodeId>(&entry.node, 1), ef, 0, stats);

    // ---- 3. Rank like ExactIndex: (distance, VectorId), keep k -------------------
    std::vector<SearchResult> results;
    results.reserve(found.size());
    for (const Candidate& c : found) results.push_back({store_.id_at(c.node), c.distance});
    std::sort(results.begin(), results.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
    });
    if (results.size() > k) results.resize(k);
    return results;
}

// =============================================================================
// Tuning and memory
// =============================================================================

void HNSWIndex::set_ef_search(std::size_t ef_search) {
    // Same rule as the constructor: 0 is meaningless, and search() uses
    // ef = 0 to mean "the default", so storing 0 here would make that loop.
    if (ef_search == 0) {
        throw std::invalid_argument("HNSWIndex::set_ef_search: ef_search must be at least 1");
    }
    // Only the default changes. M and ef_construction stay fixed, because
    // they determined how the existing graph was built.
    params_.ef_search = ef_search;
}

MemoryUsage HNSWIndex::memory_usage() const {
    MemoryUsage m;
    m.vectors = store_.vector_bytes();
    m.ids = store_.id_bytes();

    // Graph: the nodes_ array itself, then each node's per-layer containers.
    // Capacities are counted because that is what is allocated: a list
    // that grew and was then pruned keeps its spare slots.
    m.graph = nodes_.capacity() * sizeof(Node);
    for (const Node& n : nodes_) {
        m.graph += n.links.capacity() * sizeof(std::vector<NodeId>);  // list headers
        for (const auto& list : n.links) m.graph += list.capacity() * sizeof(NodeId);
        m.graph += n.in_degree.capacity() * sizeof(std::uint32_t);
    }
    return m;
}

// =============================================================================
// Inspecting the structure
// =============================================================================

int HNSWIndex::level(NodeId node) const {
    if (node >= nodes_.size()) {
        throw std::out_of_range("HNSWIndex::level: unknown node " + std::to_string(node));
    }
    return nodes_[node].level;
}

std::span<const NodeId> HNSWIndex::neighbors(NodeId node, int layer) const {
    require_on_layer(node, layer, "HNSWIndex::neighbors");
    return nodes_[node].links[static_cast<std::size_t>(layer)];
}

bool HNSWIndex::has_edge(NodeId from, NodeId to, int layer) const {
    if (from >= nodes_.size() || layer < 0 || layer > nodes_[from].level) return false;
    const auto& list = nodes_[from].links[static_cast<std::size_t>(layer)];
    return std::find(list.begin(), list.end(), to) != list.end();
}

std::size_t HNSWIndex::layer_size(int layer) const {
    if (layer < 0) return 0;
    return static_cast<std::size_t>(std::count_if(
        nodes_.begin(), nodes_.end(), [layer](const Node& n) { return n.level >= layer; }));
}

std::size_t HNSWIndex::reachable_from_entry(int layer) const {
    if (!entry_point_ || layer < 0 || layer > nodes_[*entry_point_].level) return 0;
    const auto l = static_cast<std::size_t>(layer);

    // Plain breadth-first search over outgoing links: exactly the edges a
    // search is allowed to follow.
    std::vector<bool> seen(nodes_.size(), false);
    std::vector<NodeId> frontier{*entry_point_};
    seen[*entry_point_] = true;
    std::size_t count = 0;
    while (!frontier.empty()) {
        const NodeId n = frontier.back();
        frontier.pop_back();
        ++count;
        for (NodeId m : nodes_[n].links[l]) {
            if (!seen[m]) {
                seen[m] = true;
                frontier.push_back(m);
            }
        }
    }
    return count;
}

std::size_t HNSWIndex::in_degree(NodeId node, int layer) const {
    require_on_layer(node, layer, "HNSWIndex::in_degree");
    return nodes_[node].in_degree[static_cast<std::size_t>(layer)];
}

VectorId HNSWIndex::external_id(NodeId node) const {
    if (node >= nodes_.size()) {
        throw std::out_of_range("HNSWIndex::external_id: unknown node " + std::to_string(node));
    }
    return store_.id_at(node);
}

std::optional<NodeId> HNSWIndex::node_of(VectorId id) const {
    const auto row = store_.row_of(id);
    if (!row) return std::nullopt;
    return static_cast<NodeId>(*row);
}

VectorView HNSWIndex::vector(NodeId node) const {
    if (node >= nodes_.size()) {
        throw std::out_of_range("HNSWIndex::vector: unknown node " + std::to_string(node));
    }
    return store_.view(node);
}

float HNSWIndex::distance(NodeId a, NodeId b) const {
    if (a >= nodes_.size() || b >= nodes_.size()) {
        throw std::out_of_range("HNSWIndex::distance: unknown node");
    }
    return store_.distance(a, b);
}

float HNSWIndex::distance(VectorView query, NodeId node) const {
    if (node >= nodes_.size()) {
        throw std::out_of_range("HNSWIndex::distance: unknown node " + std::to_string(node));
    }
    return store_.distance(query, node);
}

std::vector<LayerStats> HNSWIndex::stats() const {
    std::vector<LayerStats> layers;
    for (int layer = 0; layer <= max_layer_; ++layer) {
        LayerStats s;
        s.layer = layer;
        s.min_degree = std::numeric_limits<std::size_t>::max();
        for (const Node& n : nodes_) {
            if (n.level < layer) continue;  // node not on this layer
            const std::size_t degree = n.links[static_cast<std::size_t>(layer)].size();
            ++s.nodes;
            s.edges += degree;
            s.min_degree = std::min(s.min_degree, degree);
            s.max_degree = std::max(s.max_degree, degree);
            if (degree == 0) ++s.isolated;
            const NodeId id = static_cast<NodeId>(&n - nodes_.data());
            if (n.in_degree[static_cast<std::size_t>(layer)] == 0 && entry_point_ != id) {
                ++s.no_incoming;
            }
        }
        if (s.nodes == 0) s.min_degree = 0;
        s.avg_degree = s.nodes ? static_cast<double>(s.edges) / static_cast<double>(s.nodes) : 0;
        layers.push_back(s);
    }
    return layers;
}

std::vector<std::string> HNSWIndex::check_invariants() const {
    std::vector<std::string> problems;
    auto fail = [&](std::string msg) { problems.push_back(std::move(msg)); };

    if (nodes_.size() != store_.size()) {
        fail("node count " + std::to_string(nodes_.size()) + " != stored vectors " +
             std::to_string(store_.size()));
    }

    // Entry point and max layer must describe the top of the graph.
    if (nodes_.empty()) {
        if (entry_point_) fail("empty graph has an entry point");
        if (max_layer_ != -1) fail("empty graph has max_layer " + std::to_string(max_layer_));
    } else {
        int highest = 0;
        for (const Node& n : nodes_) highest = std::max(highest, n.level);
        if (max_layer_ != highest) {
            fail("max_layer " + std::to_string(max_layer_) + " != highest node level " +
                 std::to_string(highest));
        }
        if (!entry_point_) {
            fail("non-empty graph has no entry point");
        } else if (*entry_point_ >= nodes_.size()) {
            fail("entry point " + std::to_string(*entry_point_) + " does not exist");
        } else if (nodes_[*entry_point_].level != max_layer_) {
            fail("entry point " + std::to_string(*entry_point_) + " has level " +
                 std::to_string(nodes_[*entry_point_].level) + ", not max_layer " +
                 std::to_string(max_layer_));
        }
    }

    // Every adjacency list on every layer.
    for (NodeId id = 0; id < nodes_.size(); ++id) {
        const Node& n = nodes_[id];
        if (n.links.size() != static_cast<std::size_t>(n.level) + 1) {
            fail("node " + std::to_string(id) + " has " + std::to_string(n.links.size()) +
                 " adjacency lists for level " + std::to_string(n.level));
            continue;  // layer indexing below would be unreliable
        }
        for (int layer = 0; layer <= n.level; ++layer) {
            const auto& list = n.links[static_cast<std::size_t>(layer)];
            const std::string where =
                "node " + std::to_string(id) + " layer " + std::to_string(layer);
            if (list.size() > max_degree(layer)) {
                fail(where + ": degree " + std::to_string(list.size()) + " > max " +
                     std::to_string(max_degree(layer)));
            }
            std::unordered_set<NodeId> seen;
            for (NodeId to : list) {
                if (to >= nodes_.size()) {
                    fail(where + ": edge to unknown node " + std::to_string(to));
                } else if (nodes_[to].level < layer) {
                    fail(where + ": edge to node " + std::to_string(to) + " which only reaches layer " +
                         std::to_string(nodes_[to].level));
                }
                if (to == id) fail(where + ": self loop");
                if (!seen.insert(to).second) fail(where + ": duplicate edge to " + std::to_string(to));
            }
        }
    }
    // Tracked in-degrees must match a recount of all edges.
    for (NodeId id = 0; id < nodes_.size(); ++id) {
        if (nodes_[id].in_degree.size() != nodes_[id].links.size()) {
            fail("node " + std::to_string(id) + " has in-degree counters for " +
                 std::to_string(nodes_[id].in_degree.size()) + " layers, links for " +
                 std::to_string(nodes_[id].links.size()));
        }
    }
    if (problems.empty()) {
        std::vector<std::vector<std::uint32_t>> counted(nodes_.size());
        for (NodeId id = 0; id < nodes_.size(); ++id) counted[id].assign(nodes_[id].links.size(), 0);
        for (const Node& n : nodes_)
            for (std::size_t l = 0; l < n.links.size(); ++l)
                for (NodeId to : n.links[l]) ++counted[to][l];
        for (NodeId id = 0; id < nodes_.size(); ++id)
            for (std::size_t l = 0; l < counted[id].size(); ++l)
                if (counted[id][l] != nodes_[id].in_degree[l]) {
                    fail("node " + std::to_string(id) + " layer " + std::to_string(l) +
                         ": tracked in-degree " + std::to_string(nodes_[id].in_degree[l]) +
                         " != actual " + std::to_string(counted[id][l]));
                }
    }
    return problems;
}

std::string HNSWIndex::describe(std::size_t max_nodes) const {
    std::ostringstream out;
    out << "HNSWIndex: " << size() << " nodes, dim " << dim() << ", metric "
        << metric_name(metric()) << ", M " << params_.M << ", M0 " << m0_
        << ", mL " << std::fixed << std::setprecision(3) << level_mult_ << "\n";
    if (empty()) {
        out << "  (empty: no entry point, max layer -1)\n";
        return out.str();
    }
    out << "  entry point: node " << *entry_point_ << " (id " << store_.id_at(*entry_point_)
        << "), max layer " << max_layer_ << "\n\n";

    // Per-layer table, top layer first (the order a search visits them).
    out << "  layer   nodes   edges   avg deg   min   max   isolated   no-incoming   reachable\n";
    const auto layers = stats();
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        out << "  " << std::setw(5) << it->layer << std::setw(8) << it->nodes << std::setw(8)
            << it->edges << std::setw(10) << std::setprecision(2) << it->avg_degree
            << std::setw(6) << it->min_degree << std::setw(6) << it->max_degree
            << std::setw(11) << it->isolated << std::setw(14) << it->no_incoming
            << std::setw(12) << reachable_from_entry(it->layer) << "\n";
    }

    // Adjacency lists of the first max_nodes nodes, highest layer first.
    out << "\n";
    const std::size_t shown = std::min(max_nodes, nodes_.size());
    for (NodeId id = 0; id < shown; ++id) {
        const Node& n = nodes_[id];
        out << "  node " << id << " (id " << store_.id_at(id) << ", level " << n.level
            << (entry_point_ == id ? ", ENTRY" : "") << ")\n";
        for (int layer = n.level; layer >= 0; --layer) {
            out << "    L" << layer << ": [";
            const auto& list = n.links[static_cast<std::size_t>(layer)];
            for (std::size_t i = 0; i < list.size(); ++i) out << (i ? ", " : "") << list[i];
            out << "]\n";
        }
    }
    if (shown < nodes_.size()) out << "  ... " << nodes_.size() - shown << " more nodes\n";
    return out.str();
}

}  // namespace vecdb
