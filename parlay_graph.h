#pragma once
#include <vector>
#include <limits>
#include <cmath>
#include <algorithm>
#include <parlay/sequence.h>
#include <parlay/primitives.h>
#include <parlay/io.h>
#include "graph_utils.h"   

using vertex         = int;
using wtype          = float;
using weighted_graph = parlay::sequence<parlay::sequence<std::pair<vertex, wtype>>>;
using utils          = graph_utils<vertex>;

constexpr wtype INF = std::numeric_limits<wtype>::infinity();

struct SSSPResult {
    std::vector<wtype> dist;
    long relaxations;
};

inline bool verify(const std::vector<wtype>& ref, const std::vector<wtype>& test) {
    if (ref.size() != test.size()) return false;
    for (size_t i = 0; i < ref.size(); i++) {
        if (std::isinf(ref[i]) && std::isinf(test[i])) continue;
        if (std::abs(ref[i] - test[i]) > 1e-3f) return false;
    }
    return true;
}

inline weighted_graph loadGraph(const std::string& path,
                                wtype minw = 1.0f, wtype maxw = 100.0f) {
    auto G = utils::read_symmetric_graph_from_file(path);
    return utils::add_weights<wtype>(G, minw, maxw);
}

inline weighted_graph buildTestGraph(
        int n, std::vector<std::tuple<vertex, vertex, wtype>> edgeList) {
    std::vector<std::vector<std::pair<vertex, wtype>>> adj(n);
    for (auto& [u, v, w] : edgeList) {
        adj[u].push_back({v, w});
        adj[v].push_back({u, w});
    }
    for (auto& a : adj) std::sort(a.begin(), a.end());
    return parlay::tabulate(n, [&](long u) {
        return parlay::sequence<std::pair<vertex, wtype>>(
            adj[u].begin(), adj[u].end());
    });
}
