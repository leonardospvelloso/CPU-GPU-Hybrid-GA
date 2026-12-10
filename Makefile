# ParlayLib source tree (set via environment or override on command line)
# e.g.:  make PARLAY_HOME=/path/to/parlaylib
PARLAY_HOME ?= $(HOME)/parlaylib

CXX      = g++
MPICXX   = mpicxx
NVCC     = nvcc
CXXFLAGS = -std=c++17 -O2 -Wall -fopenmp \
           -I$(PARLAY_HOME)/include \
           -I$(PARLAY_HOME)/examples/helper
NVCCFLAGS = -std=c++17 -O2 --expt-relaxed-constexpr \
            -I$(PARLAY_HOME)/include \
            -I$(PARLAY_HOME)/examples/helper \
            -Xcompiler "-Wall"

# ── Delta Stepping ────────────────────────────────────────────────────────────
HEADERS_SEQ = parlay_graph.h dijkstra.h delta_stepping.h sm_delta_stepping.h
HEADERS_MPI = parlay_graph.h dijkstra.h mpi_delta_stepping.h hybrid_delta_stepping.h

sssp: main.cpp $(HEADERS_SEQ)
	$(CXX) $(CXXFLAGS) main.cpp -o sssp

sssp_mpi: main_mpi.cpp $(HEADERS_MPI)
	$(MPICXX) $(CXXFLAGS) main_mpi.cpp -o sssp_mpi

# ── Luby MIS ──────────────────────────────────────────────────────────────────
HEADERS_MIS     = parlay_graph.h mis_types.h luby_seq.h luby_omp.h
HEADERS_MIS_MPI = parlay_graph.h mis_types.h luby_mpi.h luby_hybrid.h
HEADERS_MIS_GPU = parlay_graph.h mis_types.h luby_seq.h luby_gpu.cuh luby_cpu_gpu.cuh

mis: main_mis.cpp $(HEADERS_MIS)
	$(CXX) $(CXXFLAGS) main_mis.cpp -o mis

mis_mpi: main_mis_mpi.cpp $(HEADERS_MIS_MPI)
	$(MPICXX) $(CXXFLAGS) main_mis_mpi.cpp -o mis_mpi

mis_gpu: main_mis_gpu.cu $(HEADERS_MIS_GPU)
	$(NVCC) $(NVCCFLAGS) main_mis_gpu.cu -o mis_gpu

# ── Targets ───────────────────────────────────────────────────────────────────
all: sssp sssp_mpi mis mis_mpi

all_gpu: all mis_gpu

clean:
	rm -f sssp sssp_mpi mis mis_mpi mis_gpu

.PHONY: all all_gpu clean
