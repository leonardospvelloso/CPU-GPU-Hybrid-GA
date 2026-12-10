#!/usr/bin/env python3
"""
Convert a SNAP edge-list file to ParlayLib adjacency graph text format.

SNAP format:   lines "u v" (space or tab separated), comment lines start with #
ParlayLib fmt: line 1 = "n m"
               line 2 = space-separated degrees
               line 3 = space-separated delta-encoded edge list
                        (first neighbour per vertex stored as absolute ID,
                         subsequent neighbours stored as delta from previous)

Edges are deduplicated and stored as undirected (both (u,v) and (v,u)).
Node IDs are remapped to 0..n-1.

Usage:
  # Single SNAP file
  python3 convert_snap_to_parlay.py facebook/0.edges -o graphs/fb_0.adj

  # Merge multiple files into one graph
  python3 convert_snap_to_parlay.py facebook/*.edges -o graphs/fb_all.adj
"""

import argparse
import gzip
import os
from collections import defaultdict


def open_path(path):
    """Open a plain or gzip-compressed text file."""
    return gzip.open(path, 'rt') if path.endswith('.gz') else open(path)


def load_edges(paths):
    edges = set()
    for path in paths:
        with open_path(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                u, v = int(parts[0]), int(parts[1])
                if u != v:
                    edges.add((min(u, v), max(u, v)))
    return edges


def write_parlay(adj, n, m, outfile):
    os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)
    with open(outfile, 'w') as f:
        f.write(f"{n} {m}\n")
        f.write(" ".join(str(len(adj[u])) for u in range(n)) + "\n")
        tokens = []
        for u in range(n):
            nbrs = adj[u]
            if not nbrs:
                continue
            tokens.append(str(nbrs[0]))
            for i in range(1, len(nbrs)):
                tokens.append(str(nbrs[i] - nbrs[i - 1]))
        f.write(" ".join(tokens) + "\n")


def convert(input_paths, outfile):
    edges = load_edges(input_paths)

    nodes = sorted({u for e in edges for u in e})
    remap = {old: new for new, old in enumerate(nodes)}
    n = len(nodes)

    adj = defaultdict(list)
    for u, v in edges:
        adj[remap[u]].append(remap[v])
        adj[remap[v]].append(remap[u])

    for u in range(n):
        adj[u].sort()

    m = sum(len(adj[u]) for u in range(n))
    write_parlay(adj, n, m, outfile)
    print(f"Wrote {outfile}  (n={n}, m={m})")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('inputs', nargs='+', help='SNAP .edges file(s)')
    p.add_argument('-o', '--output', required=True, help='output .adj file')
    args = p.parse_args()
    convert(args.inputs, args.output)
