#pragma once
#include <cuda_runtime.h>
#include <vector>
#include "mis_types.h"

#define MIS_CUDA_CHECK(call) do {\
    cudaError_t _err = (call);\
    if (_err != cudaSuccess) {\
        fprintf(stderr, "CUDA error %s:%d: %s\n",\
                __FILE__, __LINE__, cudaGetErrorString(_err));\
        exit(1);\
    }\
} while (0)

__device__ __forceinline__ float lubyHashFloatGPU(int v, int round) {
    unsigned h = (unsigned)v * 2654435761u ^ (unsigned)round * 2246822519u;
    h ^= h >> 16; h *= 0x45d9f3bu; h ^= h >> 16;
    return (h & 0x00FFFFFFu) * (1.0f / (float)0x01000000u);
}

__global__ void lubyFindLocalMin(
    const int* __restrict__ active,
    const int* __restrict__ offsets,
    const int* __restrict__ edge_dst,
    int* __restrict__ is_local_min,
    int n, int round)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n){
        return;
    }
    if (!active[v]) { 
        is_local_min[v] = 0; 
        return; 
    }

    float rv = lubyHashFloatGPU(v, round);
    bool local_min = true;
    for (int i = offsets[v]; i < offsets[v + 1]; i++) {
        int u = edge_dst[i];
        if (!active[u]){
            continue;
        }
        float ru = lubyHashFloatGPU(u, round);
        if (ru < rv || (ru == rv && u < v)){ 
            local_min = false; 
            break;
        }
    }
    is_local_min[v] = local_min ? 1 : 0;
}


__global__ void lubyApplyMIS(
    int* __restrict__ active,
    int* __restrict__ in_mis,
    const int* __restrict__ is_local_min,
    const int* __restrict__ offsets,
    const int* __restrict__ edge_dst,
    int n)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || !is_local_min[v]){
        return;
    }
    in_mis[v] = 1;
    active[v]  = 0;
    for (int i = offsets[v]; i < offsets[v + 1]; i++)
        active[edge_dst[i]] = 0;
}


__global__ void lubyCountActive(const int* __restrict__ active, int n, int* count) {
    extern __shared__ int sdata[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (gid < n && active[gid]) ? 1 : 0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(count, sdata[0]);
}

struct GpuLuby {
    const weighted_graph& G;

    int*  d_active       = nullptr;
    int*  d_in_mis       = nullptr;
    int*  d_is_local_min = nullptr;
    int*  d_offsets      = nullptr;
    int*  d_edge_dst     = nullptr;
    int*  d_count        = nullptr;
    int   n = 0;

    void allocAndCopy() {
        n = (int)G.size();

        // Build flat CSR from ParlayLib adjacency list
        std::vector<int> offsets(n + 1, 0);
        for (int u = 0; u < n; u++)
            offsets[u + 1] = offsets[u] + (int)G[u].size();
        int m = offsets[n];

        std::vector<int> edge_dst(m);
        for (int u = 0; u < n; u++)
            for (int j = 0; j < (int)G[u].size(); j++)
                edge_dst[offsets[u] + j] = G[u][j].first;

        MIS_CUDA_CHECK(cudaMalloc(&d_active,       n * sizeof(int)));
        MIS_CUDA_CHECK(cudaMalloc(&d_in_mis,       n * sizeof(int)));
        MIS_CUDA_CHECK(cudaMalloc(&d_is_local_min, n * sizeof(int)));
        MIS_CUDA_CHECK(cudaMalloc(&d_offsets,  (n + 1) * sizeof(int)));
        MIS_CUDA_CHECK(cudaMalloc(&d_edge_dst, m * sizeof(int)));
        MIS_CUDA_CHECK(cudaMalloc(&d_count,    sizeof(int)));

        std::vector<int> init_active(n, 1);
        MIS_CUDA_CHECK(cudaMemcpy(d_active,   init_active.data(), n*sizeof(int),   cudaMemcpyHostToDevice));
        MIS_CUDA_CHECK(cudaMemset(d_in_mis, 0, n * sizeof(int)));
        MIS_CUDA_CHECK(cudaMemcpy(d_offsets,  offsets.data(),  (n+1)*sizeof(int),  cudaMemcpyHostToDevice));
        MIS_CUDA_CHECK(cudaMemcpy(d_edge_dst, edge_dst.data(), m*sizeof(int),      cudaMemcpyHostToDevice));
    }

    void freeAll() {
        cudaFree(d_active);  cudaFree(d_in_mis);  cudaFree(d_is_local_min);
        cudaFree(d_offsets); cudaFree(d_edge_dst); cudaFree(d_count);
    }

    MISResult run() {
        allocAndCopy();
        const int BLOCK = 256;
        int grid = (n + BLOCK - 1) / BLOCK;
        int rounds = 0;

        while (true) {
            // Count active vertices (shared-memory reduction + atomicAdd per block)
            MIS_CUDA_CHECK(cudaMemset(d_count, 0, sizeof(int)));
            lubyCountActive<<<grid, BLOCK, BLOCK * sizeof(int)>>>(d_active, n, d_count);
            MIS_CUDA_CHECK(cudaDeviceSynchronize());

            int active_count = 0;
            MIS_CUDA_CHECK(cudaMemcpy(&active_count, d_count, sizeof(int),
                                      cudaMemcpyDeviceToHost));
            if (active_count == 0) break;
            ++rounds;

            lubyFindLocalMin<<<grid, BLOCK>>>(d_active, d_offsets, d_edge_dst,
                                              d_is_local_min, n, rounds);
            MIS_CUDA_CHECK(cudaDeviceSynchronize());

            lubyApplyMIS<<<grid, BLOCK>>>(d_active, d_in_mis, d_is_local_min,
                                          d_offsets, d_edge_dst, n);
            MIS_CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<int> h_in_mis(n);
        MIS_CUDA_CHECK(cudaMemcpy(h_in_mis.data(), d_in_mis, n * sizeof(int),
                                  cudaMemcpyDeviceToHost));
        freeAll();
        return {h_in_mis, rounds};
    }
};

inline MISResult gpuLuby(const weighted_graph& G) {
    GpuLuby alg{G};
    return alg.run();
}
