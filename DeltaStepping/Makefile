PARLAY_HOME ?= $(HOME)/parlaylib

CXX      = g++
MPICXX   = mpicxx
NVCC     = nvcc

# -I.. so dijkstra.h can find parlay_graph.h in the parent directory
CXXFLAGS  = -std=c++17 -O2 -Wall -fopenmp \
            -I.. \
            -I$(PARLAY_HOME)/include \
            -I$(PARLAY_HOME)/examples/helper

NVCCFLAGS = -std=c++17 -O2 --expt-relaxed-constexpr \
            -I.. \
            -I$(PARLAY_HOME)/include \
            -I$(PARLAY_HOME)/examples/helper \
            -Xcompiler "-fopenmp" -Xcompiler "-Wall"

HEADERS_CPU = ../parlay_graph.h dijkstra.h delta_stepping.h sm_delta_stepping.h
HEADERS_MPI = ../parlay_graph.h dijkstra.h mpi_delta_stepping.h hybrid_delta_stepping.h
HEADERS_GPU = ../parlay_graph.h dijkstra.h delta_stepping_gpu.cuh delta_stepping_cpu_gpu.cuh

sssp: ../main.cpp $(HEADERS_CPU)
	$(CXX) $(CXXFLAGS) ../main.cpp -o sssp

sssp_mpi: main_mpi.cpp $(HEADERS_MPI)
	$(MPICXX) $(CXXFLAGS) main_mpi.cpp -o sssp_mpi

sssp_gpu: main_sssp_gpu.cu $(HEADERS_GPU)
	$(NVCC) $(NVCCFLAGS) main_sssp_gpu.cu -o sssp_gpu

all: sssp sssp_mpi
all_gpu: all sssp_gpu

clean:
	rm -f sssp sssp_mpi sssp_gpu

.PHONY: all all_gpu clean
