#pragma once
#include <queue>
#include "parlay_graph.h"

inline SSSPResult dijkstra(const weighted_graph& G, int src) {
    int n = (int)G.size();
    SSSPResult res;
    res.dist.assign(n, INF);
    res.relaxations = 0;
    res.dist[src] = 0.0f;

    using P = std::pair<wtype, vertex>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    pq.push({0.0f, src});

    while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        if (d > res.dist[u]) continue;

        for (auto& [v, w] : G[u]) {
            res.relaxations++;
            wtype nd = res.dist[u] + w;
            if (nd < res.dist[v]) {
                res.dist[v] = nd;
                pq.push({nd, v});
            }
        }
    }
    return res;
}
