#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <omp.h>
#include "mis_types.h"

//     GPU kernel processes [0, split)  → writes d_is_local_min[0..split)
//     CPU OpenMP processes [split, n)  → writes h_is_local_min[split..n)
//     Each side needs r(u) for any neighbor u, but r(u) = lubyHashFloat(u, round)
//     is a pure hash — no data exchange required.
//     Each side reads active[] (read-only this phase) from its own copy.
//     cudaDeviceSynchronize() joins the two streams.
//     ► No transfers between Phase 1 and Phase 2.
//       The GPU needs d_is_local_min[0..split) for its Phase 2 — already on device.
//       The CPU needs h_is_local_min[split..n) for its Phase 2 — already on host.
//
//   Phase 2 — MIS application (CONCURRENT):
//     GPU kernel: for each MIS vertex v in [0, split), set d_active[v]=0 and
//                 d_active[neighbor]=0 for all neighbors (anywhere in graph).
//     CPU OpenMP: for each MIS vertex v in [split, n), set h_active[v]=0 and
//                 h_active[neighbor]=0 for all neighbors (anywhere in graph).
//     cudaDeviceSynchronize() joins the two streams.
//
//   Merge active[] (sequential, 2*n integers transferred):
//     After Phase 2 both d_active and h_active are partially correct:
//       d_active[u] = 0  if a GPU MIS vertex (or its neighbor) touches u
//       h_active[u] = 0  if a CPU MIS vertex (or its neighbor) touches u
//     The final value is the AND:  active[u] = d_active[u] & h_active[u]
//     Step 1 — download d_active[0..n) → h_tmp  (n ints GPU→CPU)
//     Step 2 — CPU:  h_active[v] &= h_tmp[v]    (O(n), no transfer)
//     Step 3 — upload h_active[0..n) → d_active  (n ints CPU→GPU)
//     Both d_active and h_active now hold the identical merged result.
//
//   Termination (CONCURRENT with GPU counting d_active[0..split)):
//     CPU counts h_active[split..n) while GPU kernel runs.
//     h_active is in sync (merged) at the start of each round, so this is safe.
//
// Transfer budget per round:  ~2n integers  (vs ~2.5n in the GPU-only Phase-2 design)
// CPU participates in both Phase 1 AND Phase 2 computation.


//Defines throughput ratio for GPu-CPU
#ifndef GPU_SPEEDUP
#define GPU_SPEEDUP 6.0f
#endif

// Partition split -- GPU gets gpu_fraction of total edges defined by throughput ratio (~85% for 6)
inline int computeSplitMIS(const weighted_graph& G) {
    int  n = (int) G.size();
    long total_m = 0;

    for (int v = 0; v < n; v++) {
        total_m += (int)G[v].size();
    }

    float gpu_fraction = GPU_SPEEDUP/(GPU_SPEEDUP + 1.0f);
    long  target = (long)(total_m * gpu_fraction);
    long  c = 0;

    for (int v = 0; v < n; v++) {
        c += (int)G[v].size();
        if (c >= target){
            return v + 1;
        } 
    }
    return n;
}

#define CPU_GPU_CHECK(call) do {\
    cudaError_t _e = (call);\
    if (_e != cudaSuccess) {\
        fprintf(stderr, "CUDA error %s:%d: %s\n",\
                __FILE__, __LINE__, cudaGetErrorString(_e));\
        exit(1);\
    }\
} while(0)



// Rather than communicating local probabilities to each neighbor, we use hash functions to avoid comm overhead
__device__ __forceinline__ float cpuGpuHashFloat(int v, int round) {
    unsigned h = (unsigned)v * 2654435761u ^ (unsigned)round * 2246822519u;
    h ^= h >> 16; h *= 0x45d9f3bu; h ^= h >> 16;
    return (h & 0x00FFFFFFu) * (1.0f / (float)0x01000000u);
}

// Find local minimum up to some split
__global__ void cpuGpuFindLocalMin(const int* __restrict__ active, const int* __restrict__ offsets, const int* __restrict__ edge_dst,
    int* __restrict__ is_local_min, int split, int round)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= split) return;
    if (!active[v]) { is_local_min[v] = 0; return; }
    float rv = cpuGpuHashFloat(v, round);
    bool local_min = true;
    for (int i = offsets[v]; i < offsets[v + 1]; i++) {
        int u = edge_dst[i];
        if (!active[u]) continue;
        float ru = cpuGpuHashFloat(u, round);
        if (ru < rv || (ru == rv && u < v)) { local_min = false; break; }
    }
    is_local_min[v] = local_min ? 1 : 0;
}

__global__ void cpuGpuApplyMIS(int* __restrict__ active, int* __restrict__ in_mis, const int* __restrict__ is_local_min,
    const int* __restrict__ offsets, const int* __restrict__ edge_dst,int split)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= split || !is_local_min[v]) return;
    in_mis[v] = 1;
    active[v]  = 0;
    for (int i = offsets[v]; i < offsets[v + 1]; i++)
        active[edge_dst[i]] = 0;
}

// Count active vertices in [0, split) using shared-memory reduction.
__global__ void cpuGpuCountActive(const int* __restrict__ active, int split, int* count) {
    extern __shared__ int sdata[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (gid < split && active[gid]) ? 1 : 0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(count, sdata[0]);
}

// ── Host struct ───────────────────────────────────────────────────────────────

struct CpuGpuLuby {
    const weighted_graph& G;

    int*  d_active       = nullptr;
    int*  d_in_mis       = nullptr;
    int*  d_is_local_min = nullptr;
    int*  d_offsets      = nullptr;
    int*  d_edge_dst     = nullptr;
    int*  d_count        = nullptr;
    int   n = 0, split = 0;

    void allocAndCopy(const std::vector<int>& h_active) {
        n     = (int)G.size();
        split = computeSplitMIS(G);

        std::vector<int> offsets(n + 1, 0);
        for (int u = 0; u < n; u++) {
            offsets[u + 1] = offsets[u] + (int)G[u].size();
        }
        int m = offsets[n];

        std::vector<int> edge_dst(m);
        for (int u = 0; u < n; u++) { 
            for (int j = 0; j < (int)G[u].size(); j++) {
                edge_dst[offsets[u] + j] = G[u][j].first;
            }
        }

        CPU_GPU_CHECK(cudaMalloc(&d_active,n * sizeof(int)));
        CPU_GPU_CHECK(cudaMalloc(&d_in_mis,n * sizeof(int)));
        CPU_GPU_CHECK(cudaMalloc(&d_is_local_min, split * sizeof(int)));  // GPU partition only
        CPU_GPU_CHECK(cudaMalloc(&d_offsets,(n + 1) * sizeof(int)));
        CPU_GPU_CHECK(cudaMalloc(&d_edge_dst,m * sizeof(int)));
        CPU_GPU_CHECK(cudaMalloc(&d_count, sizeof(int)));

        CPU_GPU_CHECK(cudaMemcpy(d_active, h_active.data(), n*sizeof(int), cudaMemcpyHostToDevice));
        CPU_GPU_CHECK(cudaMemset(d_in_mis, 0, n * sizeof(int)));
        CPU_GPU_CHECK(cudaMemcpy(d_offsets, offsets.data(),  (n+1)*sizeof(int), cudaMemcpyHostToDevice));
        CPU_GPU_CHECK(cudaMemcpy(d_edge_dst, edge_dst.data(), m*sizeof(int),cudaMemcpyHostToDevice));
    }

    void freeAll() {
        cudaFree(d_active);  
        cudaFree(d_in_mis);  
        cudaFree(d_is_local_min);
        cudaFree(d_offsets); 
        cudaFree(d_edge_dst); 
        cudaFree(d_count);
    }

    MISResult run() {
        n =(int)G.size();
        split= computeSplitMIS(G);
        int nthreads = omp_get_max_threads();

        std::vector<int> h_active(n, 1);
        std::vector<int> h_in_mis(n, 0);
        std::vector<int> h_is_local_min(n, 0);  
        std::vector<int> h_tmp(n);               

        allocAndCopy(h_active);

        const int BLOCK = 256;
        int gpu_grid = (split + BLOCK - 1)/ BLOCK;
        int full_grid = (n+ BLOCK - 1) / BLOCK;
        int rounds = 0;

        while (true) {
            CPU_GPU_CHECK(cudaMemset(d_count, 0, sizeof(int)));
            cpuGpuCountActive<<<gpu_grid, BLOCK, BLOCK*sizeof(int)>>>(d_active, split, d_count);

            int cpu_count = 0;
            #pragma omp parallel for reduction(+:cpu_count) num_threads(nthreads)
            for (int v = split; v < n; v++) cpu_count += h_active[v];

            CPU_GPU_CHECK(cudaDeviceSynchronize());
            int gpu_count = 0;
            CPU_GPU_CHECK(cudaMemcpy(&gpu_count, d_count, sizeof(int), cudaMemcpyDeviceToHost));
            if (cpu_count + gpu_count == 0) break;
            ++rounds;

            cpuGpuFindLocalMin<<<gpu_grid, BLOCK>>>(d_active, d_offsets, d_edge_dst, d_is_local_min, split, rounds);

            #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads) //64 chunk sizwe
            for (int v = split; v < n; v++) {
                if (!h_active[v]) { h_is_local_min[v] = 0; continue; }
                float rv = lubyHashFloat(v, rounds);
                bool local_min = true;
                for (auto& [u, w] : G[v]) {
                    if (!h_active[u]) {
                        continue;
                    }
                    float ru = lubyHashFloat(u, rounds);
                    if (ru < rv || (ru == rv && u < v)) { 
                        local_min = false; break; 
                    }
                }
                h_is_local_min[v] = local_min ? 1 : 0;
            }

            CPU_GPU_CHECK(cudaDeviceSynchronize());
            cpuGpuApplyMIS<<<gpu_grid, BLOCK>>>(d_active, d_in_mis, d_is_local_min, d_offsets, d_edge_dst, split);

            #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads)
            for (int v = split; v < n; v++) {
                if (!h_is_local_min[v]){
                    continue;
                }
                h_in_mis[v] = 1;
                #pragma omp atomic write
                h_active[v] = 0;
                for (auto& [u, w] : G[v]) {
                    #pragma omp atomic write
                    h_active[u] = 0;
                }
            }

            CPU_GPU_CHECK(cudaDeviceSynchronize());
            CPU_GPU_CHECK(cudaMemcpy(h_tmp.data(), d_active, n*sizeof(int),
                                     cudaMemcpyDeviceToHost));
            #pragma omp parallel for num_threads(nthreads)
            for (int v = 0; v < n; v++) h_active[v] &= h_tmp[v];

            // Step 3: upload merged host view back to device.
            CPU_GPU_CHECK(cudaMemcpy(d_active, h_active.data(), n*sizeof(int),
                                     cudaMemcpyHostToDevice));
            // d_active == h_active: both now hold the complete, correct active[].
        }

        // Collect in_mis: GPU wrote d_in_mis[0..split), CPU wrote h_in_mis[split..n).
        CPU_GPU_CHECK(cudaMemcpy(h_in_mis.data(), d_in_mis, split*sizeof(int),
                                 cudaMemcpyDeviceToHost));
        freeAll();
        return {h_in_mis, rounds};
    }
};

inline MISResult cpuGpuLuby(const weighted_graph& G) {
    CpuGpuLuby alg{G};
    return alg.run();
}
