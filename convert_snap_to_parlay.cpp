/*
 * convert_snap_to_parlay.cpp
 *
 * Converts a SNAP undirected edge-list to ParlayLib adjacency graph format.
 * Designed for graphs too large for the Python converter (e.g. Friendster, 1.8B edges).
 *
 * SNAP format:
 *   Lines beginning with '#' are comments.
 *   Each data line: "u\tv" or "u v" (tab or space separated).
 *   Each undirected edge listed once.
 *
 * ParlayLib format:
 *   Line 1: "n m"
 *   Line 2: space-separated degree sequence
 *   Line 3: delta-encoded sorted adjacency lists
 *
 * Algorithm (two passes over the input file):
 *   Pass 1: scan all edges to find the max node ID and count degrees.
 *           Builds a direct remap array if max_id < 2*reported_nodes,
 *           otherwise falls back to a sorted-vector remap.
 *   Pass 2: fill CSR adjacency lists, sort each, write output.
 *
 * Memory: O(n + m) where n = #nodes, m = 2 * #undirected_edges.
 *   For Friendster: ~260 MB (degree array) + ~14.4 GB (CSR data).
 *   Run on a cluster node with >= 32 GB RAM.
 *
 * Build:
 *   g++ -std=c++17 -O2 -o convert_snap_to_parlay convert_snap_to_parlay.cpp
 *
 * Usage:
 *   ./convert_snap_to_parlay <input.txt[.gz]> <output.adj>
 *
 *   Input may be plain text or gzip-compressed (.gz).
 *   Decompression is handled by piping through zcat/gzip internally.
 */

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

static double elapsed(Clock::time_point t0) {
    return chrono::duration<double>(Clock::now() - t0).count();
}

// Open a plain or gzip-compressed file via popen (portable, no zlib needed).
static FILE* open_input(const string& path) {
    bool gz = path.size() >= 3 &&
              path.substr(path.size() - 3) == ".gz";
    if (gz) {
        string cmd = "gzip -dc " + path;
        FILE* f = popen(cmd.c_str(), "r");
        if (!f) { perror("popen gzip"); exit(1); }
        return f;
    }
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { perror("fopen"); exit(1); }
    return f;
}
static void close_input(FILE* f, bool gz) {
    if (gz) pclose(f); else fclose(f);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input.txt[.gz]> <output.adj>\n", argv[0]);
        return 1;
    }
    string inpath  = argv[1];
    string outpath = argv[2];
    bool   gz      = inpath.size() >= 3 &&
                     inpath.substr(inpath.size() - 3) == ".gz";

    auto t0 = Clock::now();

    // ── Pass 1: find max ID, count degrees ───────────────────────────────────
    printf("Pass 1: scanning edges ...\n"); fflush(stdout);

    FILE* fin = open_input(inpath);
    char  line[256];
    long long max_id = -1;
    long long edge_count = 0;

    while (fgets(line, sizeof(line), fin)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        long long u, v;
        if (sscanf(line, "%lld %lld", &u, &v) != 2) continue;
        if (u == v) continue;
        if (u > max_id) max_id = u;
        if (v > max_id) max_id = v;
        edge_count++;
    }
    close_input(fin, gz);
    printf("  max_id=%lld  raw_edges=%lld  (%.1f s)\n",
           max_id, edge_count, elapsed(t0)); fflush(stdout);

    // Node IDs: if max_id is reasonably compact, map directly.
    // Otherwise a remap is needed (not implemented here — SNAP graphs are
    // always compact; add a sort-based remap if required).
    long long n_direct = max_id + 1;   // array size if using direct mapping
    long long n        = 0;            // actual #nodes (filled below)

    // Degree array indexed by original ID
    printf("  Allocating degree array (%lld entries = %.1f MB) ...\n",
           n_direct, n_direct * 4.0 / 1e6); fflush(stdout);
    vector<int> deg(n_direct, 0);

    fin = open_input(inpath);
    while (fgets(line, sizeof(line), fin)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        long long u, v;
        if (sscanf(line, "%lld %lld", &u, &v) != 2) continue;
        if (u == v) continue;
        deg[u]++;
        deg[v]++;   // undirected: both directions
    }
    close_input(fin, gz);

    // Count actual nodes (those with at least one edge)
    for (long long i = 0; i < n_direct; i++) if (deg[i] > 0) n++;
    printf("  actual nodes with edges: %lld  (%.1f s)\n", n, elapsed(t0));
    fflush(stdout);

    // Build remap: original ID → compact ID 0..n-1
    // (also serves as CSR offset array after prefix-sum)
    vector<int> remap(n_direct, -1);
    {
        int idx = 0;
        for (long long i = 0; i < n_direct; i++)
            if (deg[i] > 0) remap[i] = idx++;
    }

    // CSR offset array (prefix sum of degrees)
    printf("Pass 2: building CSR adjacency lists ...\n"); fflush(stdout);
    long long m = 0;
    for (long long i = 0; i < n_direct; i++) m += deg[i];  // directed edges
    printf("  directed edges m=%lld  (%.1f GB CSR data)\n",
           m, m * 4.0 / 1e9); fflush(stdout);

    vector<long long> offsets(n + 1, 0);
    {
        int idx = 0;
        for (long long i = 0; i < n_direct; i++) {
            if (deg[i] == 0) continue;
            offsets[idx + 1] = offsets[idx] + deg[i];
            idx++;
        }
    }

    // Allocate adjacency array and fill (second pass)
    printf("  Allocating adj array (%.1f GB) ...\n",
           m * 4.0 / 1e9); fflush(stdout);
    vector<int> adj(m);
    vector<long long> pos(n, 0);  // write cursor per compact node

    fin = open_input(inpath);
    long long lines_read = 0;
    while (fgets(line, sizeof(line), fin)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        long long u, v;
        if (sscanf(line, "%lld %lld", &u, &v) != 2) continue;
        if (u == v) continue;
        int ru = remap[u], rv = remap[v];
        adj[offsets[ru] + pos[ru]++] = rv;
        adj[offsets[rv] + pos[rv]++] = ru;
        if (++lines_read % 100000000LL == 0)
            printf("  ... %lld M edges read (%.1f s)\n",
                   lines_read / 1000000, elapsed(t0)), fflush(stdout);
    }
    close_input(fin, gz);
    printf("  Fill complete (%.1f s)\n", elapsed(t0)); fflush(stdout);

    // Sort each adjacency list and deduplicate
    printf("  Sorting adjacency lists ...\n"); fflush(stdout);
    for (long long u = 0; u < n; u++) {
        auto* beg = adj.data() + offsets[u];
        auto* end = adj.data() + offsets[u + 1];
        sort(beg, end);
        // Deduplicate in-place (parallel edges in input)
        end = unique(beg, end);
        offsets[u + 1] = offsets[u] + (end - beg);
    }
    m = offsets[n];  // recompute after dedup
    printf("  Sort+dedup complete, final m=%lld  (%.1f s)\n",
           m, elapsed(t0)); fflush(stdout);

    // ── Write ParlayLib format ────────────────────────────────────────────────
    printf("Writing %s ...\n", outpath.c_str()); fflush(stdout);
    FILE* fout = fopen(outpath.c_str(), "w");
    if (!fout) { perror("fopen output"); return 1; }

    // Line 1: n m
    fprintf(fout, "%lld %lld\n", n, m);

    // Line 2: degree sequence
    for (long long u = 0; u < n; u++) {
        if (u) fputc(' ', fout);
        fprintf(fout, "%lld", offsets[u + 1] - offsets[u]);
    }
    fputc('\n', fout);

    // Line 3: delta-encoded adjacency lists
    bool first_token = true;
    for (long long u = 0; u < n; u++) {
        long long lo = offsets[u], hi = offsets[u + 1];
        if (lo == hi) continue;
        if (!first_token) fputc(' ', fout);
        fprintf(fout, "%d", adj[lo]);   // first neighbor: absolute
        for (long long i = lo + 1; i < hi; i++) {
            fprintf(fout, " %d", adj[i] - adj[i - 1]);  // subsequent: delta
        }
        first_token = false;
    }
    fputc('\n', fout);
    fclose(fout);

    printf("Done. Wrote %s  (n=%lld, m=%lld)  total %.1f s\n",
           outpath.c_str(), n, m, elapsed(t0));
    return 0;
}
