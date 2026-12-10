#include <iostream>
#include <chrono>
#include <cassert>
#include <omp.h>
#include "parlay_graph.h"
#include "dijkstra.h"
#include "delta_stepping_gpu.cuh"
#include "delta_stepping_cpu_gpu.cuh"

using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<Ms>(b - a).count();
}

void testSmall() {
    //   0 --1-- 1 --2-- 2
    //    \             /
    //     -----5------
    auto G = buildTestGraph(3, {
        {0, 1, 1.0f}, {1, 2, 2.0f}, {0, 2, 5.0f}
    });
    auto ref    = dijkstra(G, 0);
    auto gpu    = gpuDeltaStepping(G, 0, 1.0f);
    auto hybrid = cpuGpuDeltaStepping(G, 0, 1.0f);

    assert(verify(ref.dist, gpu.dist)    && "GPU delta-stepping failed");
    assert(verify(ref.dist, hybrid.dist) && "CPU-GPU delta-stepping failed");
    std::cout << "✓ Small correctness test passed\n";
    std::cout << "  OMP threads: " << omp_get_max_threads() << "\n\n";
}

void benchmark(const std::string& path, int src, const std::vector<float>& deltas) {
    std::cout << "Loading " << path << " via ParlayLib ...\n";
    auto G = loadGraph(path);
    int  n = (int)G.size();
    long m = 0; for (int u = 0; u < n; u++) m += G[u].size();
    std::cout << "  n=" << n << "  m=" << m
              << "  CPU threads=" << omp_get_max_threads() << "\n\n";

    // Reference
    auto t0  = Clock::now();
    auto ref = dijkstra(G, src);
    double t_ref = ms(t0, Clock::now());
    std::cout << "Dijkstra (reference)\n";
    std::cout << "  time=" << t_ref << " ms  relax=" << ref.relaxations << "\n\n";

    for (float d : deltas) {
        auto t1  = Clock::now();
        auto gpu = gpuDeltaStepping(G, src, d);
        double t_gpu = ms(t1, Clock::now());

        auto t2     = Clock::now();
        auto hybrid = cpuGpuDeltaStepping(G, src, d);
        double t_hyb = ms(t2, Clock::now());

        std::cout << "Δ=" << d << "\n";
        std::cout << "  [gpu-only] time=" << t_gpu << " ms"
                  << "  correct=" << (verify(ref.dist, gpu.dist) ? "YES" : "NO")
                  << "  speedup=" << t_ref / t_gpu << "x\n";
        std::cout << "  [cpu-gpu]  time=" << t_hyb << " ms"
                  << "  relax=" << hybrid.relaxations
                  << "  correct=" << (verify(ref.dist, hybrid.dist) ? "YES" : "NO")
                  << "  speedup=" << t_ref / t_hyb << "x\n\n";
    }
}

int main(int argc, char** argv) {
    testSmall();
    if (argc < 2) {
        std::cout << "Usage: ./sssp_gpu <graph.adj> [src] [delta1 delta2 ...]\n";
        return 0;
    }
    std::string path = argv[1];
    int src = (argc >= 3) ? std::stoi(argv[2]) : 0;
    std::vector<float> deltas = {1.0f, 5.0f, 10.0f, 50.0f, 100.0f};
    if (argc >= 4) {
        deltas.clear();
        for (int i = 3; i < argc; i++) deltas.push_back(std::stof(argv[i]));
    }
    benchmark(path, src, deltas);
    return 0;
}
