#pragma once
#include <vector>
#include "parlay_graph.h"

struct MISResult {
    std::vector<int> in_mis;   // 1 if vertex is in MIS, 0 otherwise
    int rounds;
};

// Deterministic hash-based float in [0,1) — same result for same (v, round)
// on all ranks/threads, so no communication needed to agree on random values.
inline float lubyHashFloat(int v, int round) {
    unsigned h = (unsigned)v * 2654435761u ^ (unsigned)round * 2246822519u;
    h ^= h >> 16; h *= 0x45d9f3bu; h ^= h >> 16;
    return (h & 0x00FFFFFFu) * (1.0f / (float)0x01000000u);
}

// Returns true iff mis is a valid maximal independent set of G.
inline bool verifyMIS(const weighted_graph& G, const std::vector<int>& mis) {
    int n = (int)G.size();
    // Independence: no two adjacent vertices both in MIS
    for (int v = 0; v < n; v++) {
        if (!mis[v]) continue;
        for (auto& [u, w] : G[v])
            if (mis[u]) return false;
    }
    // Maximality: every non-MIS vertex has at least one MIS neighbor
    for (int v = 0; v < n; v++) {
        if (mis[v]) continue;
        bool has = false;
        for (auto& [u, w] : G[v])
            if (mis[u]) { has = true; break; }
        if (!has) return false;
    }
    return true;
}
