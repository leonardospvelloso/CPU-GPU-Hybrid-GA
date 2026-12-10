PARLAY_HOME ?= $(HOME)/parlaylib

CXX      = g++
MPICXX   = mpicxx
NVCC     = nvcc

# -I.. so mis_types.h can find parlay_graph.h in the parent directory
CXXFLAGS  = -std=c++17 -O2 -Wall -fopenmp \
            -I.. \
            -I$(PARLAY_HOME)/include \
            -I$(PARLAY_HOME)/examples/helper

NVCCFLAGS = -std=c++17 -O2 --expt-relaxed-constexpr \
            -I.. \
            -I$(PARLAY_HOME)/include \
            -I$(PARLAY_HOME)/examples/helper \
            -Xcompiler "-fopenmp" -Xcompiler "-Wall"

HEADERS_CPU = ../parlay_graph.h mis_types.h luby_seq.h luby_omp.h
HEADERS_MPI = ../parlay_graph.h mis_types.h luby_mpi.h luby_hybrid.h
HEADERS_GPU = ../parlay_graph.h mis_types.h luby_seq.h luby_gpu.cuh luby_cpu_gpu.cuh

mis: main_mis.cpp $(HEADERS_CPU)
	$(CXX) $(CXXFLAGS) main_mis.cpp -o mis

mis_mpi: main_mis_mpi.cpp $(HEADERS_MPI)
	$(MPICXX) $(CXXFLAGS) main_mis_mpi.cpp -o mis_mpi

mis_gpu: main_mis_gpu.cu $(HEADERS_GPU)
	$(NVCC) $(NVCCFLAGS) main_mis_gpu.cu -o mis_gpu

all: mis mis_mpi
all_gpu: all mis_gpu

clean:
	rm -f mis mis_mpi mis_gpu

.PHONY: all all_gpu clean
