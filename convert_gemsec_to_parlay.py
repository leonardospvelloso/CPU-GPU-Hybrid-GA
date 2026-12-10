#!/usr/bin/env python3
"""
Convert GEMSEC Facebook CSV edge lists to ParlayLib adjacency graph format.

GEMSEC format:
  Line 1: header "node_1,node_2"
  Line 2+: one undirected edge per line "u,v"
  Nodes are already indexed from 0 but may not be contiguous.

ParlayLib format:
  Line 1: "n m"          (n vertices, m directed edges = 2 * undirected edges)
  Line 2: space-separated degree sequence
  Line 3: delta-encoded adjacency lists

Usage:
  # Single graph
  python3 convert_gemsec_to_parlay.py facebook_clean_data/politician_edges.csv \
          -o graphs/gemsec_politician.adj

  # All graphs at once
  python3 convert_gemsec_to_parlay.py facebook_clean_data/*_edges.csv \
          --outdir graphs/
"""

import argparse
import os
from collections import defaultdict


def read_gemsec_csv(path):
    edges = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i == 0:          # skip header "node_1,node_2"
                continue
            line = line.strip()
            if not line:
                continue
            u, v = line.split(',')
            edges.append((int(u), int(v)))
    return edges


def convert(raw_edges, outfile):
    # Deduplicate and remove self-loops; treat as undirected
    edge_set = set()
    for u, v in raw_edges:
        if u != v:
            edge_set.add((min(u, v), max(u, v)))

    # Remap node IDs to 0..n-1 (GEMSEC is usually already contiguous, but
    # remapping is free and guards against any gaps)
    all_nodes = sorted({x for e in edge_set for x in e})
    remap = {old: new for new, old in enumerate(all_nodes)}
    n = len(all_nodes)

    adj = defaultdict(list)
    for u, v in edge_set:
        ru, rv = remap[u], remap[v]
        adj[ru].append(rv)
        adj[rv].append(ru)

    for u in range(n):
        adj[u].sort()

    m = sum(len(adj[u]) for u in range(n))   # directed (both ways)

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

    print(f"  {outfile}  (n={n:,}  undirected_edges={len(edge_set):,})")


def stem(path):
    """'politician_edges.csv' → 'gemsec_politician'"""
    base = os.path.basename(path)          # politician_edges.csv
    name = base.replace('_edges.csv', '') \
               .replace('.csv', '')         # politician
    return f"gemsec_{name}"


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('inputs', nargs='+', help='GEMSEC *_edges.csv file(s)')
    p.add_argument('-o', '--output',  default=None,
                   help='Output .adj file (single input only)')
    p.add_argument('--outdir', default='graphs',
                   help='Output directory when converting multiple files (default: graphs/)')
    args = p.parse_args()

    if args.output and len(args.inputs) > 1:
        p.error('-o / --output can only be used with a single input file')

    print("Converting GEMSEC Facebook graphs to ParlayLib format...")
    for path in sorted(args.inputs):
        outfile = args.output if args.output else \
                  os.path.join(args.outdir, stem(path) + '.adj')
        raw = read_gemsec_csv(path)
        convert(raw, outfile)

    print("Done.")
