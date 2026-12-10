#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <climits>
#include <omp.h>
#include "dijkstra.h"   // weighted_graph, SSSPResult, INF

// CPU-GPU hybrid delta-stepping SSSP.
//
// The vertex set is partitioned so GPU and CPU finish each phase in equal time.
// Work per vertex is proportional to degree, so we split by cumulative edge count
// rather than vertex count, then bias toward the GPU by its throughput advantage:
//
//   target_edges_for_GPU = total_edges * R_gpu / (R_gpu + R_cpu)
//   split = first vertex v such that sum(degree[0..v]) >= target_edges_for_GPU
//
// GPU_SPEEDUP (default 6) is the GPU:CPU edge-throughput ratio for irregular
// graph traversal.  Adjust it based on your hardware profile.
// With GPU_SPEEDUP=6 the GPU receives ~85 % of edges and ~85 % of vertices
// (for uniform-degree graphs); for power-law graphs the vertex count can be
// much lower while the edge count stays near 85 %.
//
//   GPU partition: v in [0, split)
//   CPU partition: v in [split, n)
//
// Per bucket, per inner iteration:
//
//   Frontier scan (CONCURRENT):
//     GPU kernel scans d_dist[0..split) for vertices in [lo, hi) → d_frontier.
//     CPU OpenMP scans h_dist[split..n) for vertices in [lo, hi) → h_frontier.
//     If both empty: inner loop done.
//
//   Light-edge relaxation (CONCURRENT):
//     GPU kernel relaxes edges of d_frontier vertices via atomicMinFloat → d_dist.
//     CPU OpenMP relaxes edges of h_frontier vertices via thread-local buffers → h_dist.
//     cudaDeviceSynchronize() joins both.
//     CPU applies thread-local buffers to h_dist (serial).
//
//   Merge dist[] (2*n floats transferred):
//     Download d_dist → h_tmp; h_dist[v] = min(h_dist[v], h_tmp[v]); upload → d_dist.
//     Both d_dist and h_dist hold the identical merged result for the next scan.
//
// Heavy-edge phase follows the same concurrent pattern using settled sets S_gpu / S_cpu.
//
// Minimum occupied bucket is also found concurrently:
//   GPU kernel reduces d_dist[0..split); CPU OMP reduces h_dist[split..n).
//
// Transfer budget per bucket: ~2n floats (merge) + small counts.

// GPU:CPU edge-throughput ratio for irregular graph traversal.
// Increase if your GPU is significantly faster than the CPU threads.
#ifndef GPU_SPEEDUP
#define GPU_SPEEDUP 6.0f
#endif

// Compute the partition split point so each side processes an equal amount of
// wall-clock work.  GPU gets gpu_fraction of total edges (contiguous prefix).
inline int computeSplitDS(const weighted_graph& G) {
    int  n       = (int)G.size();
    long total_m = 0;
    for (int v = 0; v < n; v++) total_m += (int)G[v].size();
    float gpu_fraction = GPU_SPEEDUP / (GPU_SPEEDUP + 1.0f);
    long  target       = (long)(total_m * gpu_fraction);
    long  cum          = 0;
    for (int v = 0; v < n; v++) {
        cum += (int)G[v].size();
        if (cum >= target) return v + 1;
    }
    return n;
}

#define DS_CG_CHECK(call) do {                                       \
    cudaError_t _e = (call);                                         \
    if (_e != cudaSuccess) {                                         \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                    \
                __FILE__, __LINE__, cudaGetErrorString(_e));          \
        exit(1);                                                     \
    }                                                                \
} while(0)

// ── Device helpers ────────────────────────────────────────────────────────────

__device__ __forceinline__ float dsCGAtomicMin(float* addr, float val) {
    int* a = reinterpret_cast<int*>(addr);
    int  old = *a, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val) return __int_as_float(assumed);
        old = atomicCAS(a, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

// ── GPU Kernels ───────────────────────────────────────────────────────────────

// Scan [0, split) and collect vertices with dist in [lo, hi) into frontier.
__global__ void dsCGBuildFrontier(
    const float* __restrict__ dist, int split, float lo, float hi,
    int* __restrict__ frontier, int* __restrict__ count)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= split) return;
    float dv = dist[v];
    if (dv >= lo && dv < hi) {
        int pos = atomicAdd(count, 1);
        frontier[pos] = v;
    }
}

// Relax light (w <= delta) edges for each vertex in frontier; update dist via atomicMin.
__global__ void dsCGRelaxLight(
    const int*   __restrict__ frontier, int size,
    const float* __restrict__ dist,
    const int*   __restrict__ offsets,
    const int*   __restrict__ edge_dst,
    const float* __restrict__ edge_w,
    float* __restrict__ new_dist,
    float delta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    int u = frontier[idx];
    float du = dist[u];
    for (int i = offsets[u]; i < offsets[u + 1]; i++)
        if (edge_w[i] <= delta)
            dsCGAtomicMin(&new_dist[edge_dst[i]], du + edge_w[i]);
}

// Relax heavy (w > delta) edges for each vertex in settled set S.
__global__ void dsCGRelaxHeavy(
    const int*   __restrict__ S, int S_size,
    const float* __restrict__ dist,
    const int*   __restrict__ offsets,
    const int*   __restrict__ edge_dst,
    const float* __restrict__ edge_w,
    float* __restrict__ new_dist,
    float delta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S_size) return;
    int u = S[idx];
    float du = dist[u];
    for (int i = offsets[u]; i < offsets[u + 1]; i++)
        if (edge_w[i] > delta)
            dsCGAtomicMin(&new_dist[edge_dst[i]], du + edge_w[i]);
}

// Reduce to find minimum occupied bucket in [0, split).
__global__ void dsCGFindMinBucket(
    const float* __restrict__ dist, int split, float delta, int* min_bkt)
{
    extern __shared__ int sdata[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int bkt = INT_MAX;
    if (gid < split && dist[gid] < INF)
        bkt = (int)(dist[gid] / delta);
    sdata[tid] = bkt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = min(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if (tid == 0) atomicMin(min_bkt, sdata[0]);
}

// ── Host struct ───────────────────────────────────────────────────────────────

struct CpuGpuDeltaStepping {
    const weighted_graph& G;
    float delta;

    float* d_dist     = nullptr;
    int*   d_offsets  = nullptr;
    int*   d_edge_dst = nullptr;
    float* d_edge_w   = nullptr;
    int*   d_frontier = nullptr;  // scratch: GPU frontier per inner iter
    int*   d_S        = nullptr;  // GPU settled set for current bucket
    int*   d_count    = nullptr;  // scalar counter (frontier size / min bucket)
    int    n = 0, split = 0;

    void allocAndCopy(const std::vector<float>& h_dist) {
        n     = (int)G.size();
        split = computeSplitDS(G);

        std::vector<int>   offsets(n + 1, 0);
        for (int u = 0; u < n; u++)
            offsets[u + 1] = offsets[u] + (int)G[u].size();
        int m = offsets[n];

        std::vector<int>   edge_dst(m);
        std::vector<float> edge_w(m);
        for (int u = 0; u < n; u++)
            for (int j = 0; j < (int)G[u].size(); j++) {
                edge_dst[offsets[u] + j] = G[u][j].first;
                edge_w  [offsets[u] + j] = G[u][j].second;
            }

        DS_CG_CHECK(cudaMalloc(&d_dist,     n * sizeof(float)));
        DS_CG_CHECK(cudaMalloc(&d_offsets,  (n + 1) * sizeof(int)));
        DS_CG_CHECK(cudaMalloc(&d_edge_dst, m * sizeof(int)));
        DS_CG_CHECK(cudaMalloc(&d_edge_w,   m * sizeof(float)));
        DS_CG_CHECK(cudaMalloc(&d_frontier, n * sizeof(int)));
        DS_CG_CHECK(cudaMalloc(&d_S,        n * sizeof(int)));
        DS_CG_CHECK(cudaMalloc(&d_count,    sizeof(int)));

        DS_CG_CHECK(cudaMemcpy(d_dist,     h_dist.data(),   n*sizeof(float),   cudaMemcpyHostToDevice));
        DS_CG_CHECK(cudaMemcpy(d_offsets,  offsets.data(),  (n+1)*sizeof(int), cudaMemcpyHostToDevice));
        DS_CG_CHECK(cudaMemcpy(d_edge_dst, edge_dst.data(), m*sizeof(int),     cudaMemcpyHostToDevice));
        DS_CG_CHECK(cudaMemcpy(d_edge_w,   edge_w.data(),   m*sizeof(float),   cudaMemcpyHostToDevice));
    }

    void freeAll() {
        cudaFree(d_dist);  cudaFree(d_offsets); cudaFree(d_edge_dst);
        cudaFree(d_edge_w); cudaFree(d_frontier); cudaFree(d_S); cudaFree(d_count);
    }

    // Download d_dist, element-wise min with h_dist, upload result.
    // After this call d_dist == h_dist (the merged minimum).
    void mergeSync(std::vector<float>& h_dist, std::vector<float>& h_tmp, int nt) {
        DS_CG_CHECK(cudaMemcpy(h_tmp.data(), d_dist, n*sizeof(float), cudaMemcpyDeviceToHost));
        #pragma omp parallel for num_threads(nt)
        for (int v = 0; v < n; v++) h_dist[v] = std::min(h_dist[v], h_tmp[v]);
        DS_CG_CHECK(cudaMemcpy(d_dist, h_dist.data(), n*sizeof(float), cudaMemcpyHostToDevice));
    }

    SSSPResult run(int src) {
        n     = (int)G.size();
        split = computeSplitDS(G);
        int nt = omp_get_max_threads();

        std::vector<float> h_dist(n, INF);
        std::vector<float> h_tmp(n);
        h_dist[src] = 0.0f;

        allocAndCopy(h_dist);

        // Thread-local relaxation buffers (CPU side), reused each phase.
        using Buf = std::vector<std::pair<int, float>>;
        std::vector<Buf> tl(nt);

        const int BLOCK = 256;
        int gpu_grid = (split + BLOCK - 1) / BLOCK;
        long relaxations = 0;
        int current = 0;

        while (true) {
            // ── Find minimum occupied bucket (concurrent) ─────────────────
            int init = INT_MAX;
            DS_CG_CHECK(cudaMemcpy(d_count, &init, sizeof(int), cudaMemcpyHostToDevice));
            dsCGFindMinBucket<<<gpu_grid, BLOCK, BLOCK*sizeof(int)>>>(
                d_dist, split, delta, d_count);

            int cpu_min = INT_MAX;
            #pragma omp parallel for reduction(min:cpu_min) num_threads(nt)
            for (int v = split; v < n; v++)
                if (h_dist[v] < INF)
                    cpu_min = std::min(cpu_min, (int)(h_dist[v] / delta));

            DS_CG_CHECK(cudaDeviceSynchronize());
            int gpu_min = INT_MAX;
            DS_CG_CHECK(cudaMemcpy(&gpu_min, d_count, sizeof(int), cudaMemcpyDeviceToHost));

            int gmin = std::min(gpu_min, cpu_min);
            if (gmin == INT_MAX) break;
            current = gmin;

            float lo = current * delta;
            float hi = lo + delta;

            // Per-bucket settled sets
            int  d_S_size = 0;
            std::vector<int> h_S;

            // ── Inner loop: light edges ───────────────────────────────────
            while (true) {
                // Build GPU frontier (scan d_dist[0..split))
                DS_CG_CHECK(cudaMemset(d_count, 0, sizeof(int)));
                dsCGBuildFrontier<<<gpu_grid, BLOCK>>>(
                    d_dist, split, lo, hi, d_frontier, d_count);

                // Build CPU frontier concurrently (scan h_dist[split..n))
                std::vector<int> h_front;
                #pragma omp parallel num_threads(nt)
                {
                    std::vector<int> loc;
                    #pragma omp for nowait schedule(static)
                    for (int v = split; v < n; v++)
                        if (h_dist[v] >= lo && h_dist[v] < hi) loc.push_back(v);
                    #pragma omp critical
                    h_front.insert(h_front.end(), loc.begin(), loc.end());
                }

                DS_CG_CHECK(cudaDeviceSynchronize());
                int gpu_front_size = 0;
                DS_CG_CHECK(cudaMemcpy(&gpu_front_size, d_count, sizeof(int),
                                       cudaMemcpyDeviceToHost));
                if (gpu_front_size == 0 && h_front.empty()) break;

                // Accumulate into settled sets
                if (gpu_front_size > 0) {
                    DS_CG_CHECK(cudaMemcpy(d_S + d_S_size, d_frontier,
                                           gpu_front_size * sizeof(int),
                                           cudaMemcpyDeviceToDevice));
                    d_S_size += gpu_front_size;
                }
                for (int v : h_front) h_S.push_back(v);

                // Relax light edges (GPU and CPU concurrent) ──────────────
                if (gpu_front_size > 0) {
                    int g2 = (gpu_front_size + BLOCK - 1) / BLOCK;
                    dsCGRelaxLight<<<g2, BLOCK>>>(
                        d_frontier, gpu_front_size,
                        d_dist, d_offsets, d_edge_dst, d_edge_w,
                        d_dist, delta);
                }

                long local_relax = 0;
                #pragma omp parallel for schedule(dynamic,64) reduction(+:local_relax) num_threads(nt)
                for (int idx = 0; idx < (int)h_front.size(); idx++) {
                    int u = h_front[idx];
                    float du = h_dist[u];
                    int  tid = omp_get_thread_num();
                    for (auto& [v, w] : G[u]) {
                        if (w > delta) continue;
                        local_relax++;
                        float nd = du + w;
                        if (nd < h_dist[v]) tl[tid].push_back({v, nd});
                    }
                }
                relaxations += local_relax;

                DS_CG_CHECK(cudaDeviceSynchronize());

                // Apply CPU thread-local updates serially
                for (auto& buf : tl) {
                    for (auto [v, nd] : buf) h_dist[v] = std::min(h_dist[v], nd);
                    buf.clear();
                }

                // Merge: both sides now see all light-edge updates
                mergeSync(h_dist, h_tmp, nt);
            }

            // ── Heavy-edge phase (concurrent) ─────────────────────────────
            // Dedup CPU settled set
            std::sort(h_S.begin(), h_S.end());
            h_S.erase(std::unique(h_S.begin(), h_S.end()), h_S.end());

            if (d_S_size > 0) {
                int g3 = (d_S_size + BLOCK - 1) / BLOCK;
                dsCGRelaxHeavy<<<g3, BLOCK>>>(
                    d_S, d_S_size,
                    d_dist, d_offsets, d_edge_dst, d_edge_w,
                    d_dist, delta);
            }

            long heavy_relax = 0;
            #pragma omp parallel for schedule(dynamic,64) reduction(+:heavy_relax) num_threads(nt)
            for (int idx = 0; idx < (int)h_S.size(); idx++) {
                int u = h_S[idx];
                float du = h_dist[u];
                int  tid = omp_get_thread_num();
                for (auto& [v, w] : G[u]) {
                    if (w <= delta) continue;
                    heavy_relax++;
                    float nd = du + w;
                    if (nd < h_dist[v]) tl[tid].push_back({v, nd});
                }
            }
            relaxations += heavy_relax;

            DS_CG_CHECK(cudaDeviceSynchronize());

            for (auto& buf : tl) {
                for (auto [v, nd] : buf) h_dist[v] = std::min(h_dist[v], nd);
                buf.clear();
            }

            mergeSync(h_dist, h_tmp, nt);
            ++current;
        }

        freeAll();
        SSSPResult res;
        res.dist        = h_dist;
        res.relaxations = relaxations;
        return res;
    }
};

inline SSSPResult cpuGpuDeltaStepping(const weighted_graph& G, int src, float delta) {
    CpuGpuDeltaStepping ds{G, delta};
    return ds.run(src);
}
