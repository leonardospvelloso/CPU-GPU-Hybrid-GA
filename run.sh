#!/bin/bash
#SBATCH --job-name=parallel_graph
#SBATCH --output=parallel_graph_%j.out
#SBATCH --error=parallel_graph_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --partition=compute          # change to your partition name

MPI_RANKS=$SLURM_NTASKS
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ── Build ─────────────────────────────────────────────────────────────────────
# PARLAY_HOME must point to the ParlayLib source tree on the cluster, e.g.:
#   export PARLAY_HOME=$HOME/parlaylib
make clean && make all

# ── Convert graphs ────────────────────────────────────────────────────────────
mkdir -p graphs

# SNAP Facebook ego networks → ParlayLib format
python3 convert_snap_to_parlay.py facebook/*.edges -o graphs/fb_all.adj

# Graph500 edges → ParlayLib format (uncomment if you have Graph500 output)
# python3 convert_graph500_to_parlay.py graph500_edges.bin -o graphs/g500.adj
# python3 convert_graph500_to_parlay.py graph500_edges.txt --text -o graphs/g500.adj

# ═══════════════════════════════════════════════════════════════════════════════
#  DELTA STEPPING (SSSP)
# ═══════════════════════════════════════════════════════════════════════════════

echo "============================================================"
echo " SSSP: Sequential + OpenMP  ($SLURM_NTASKS threads)"
echo "============================================================"
export OMP_NUM_THREADS=$SLURM_NTASKS
./sssp graphs/fb_all.adj 0 1.0 5.0 10.0 50.0 100.0
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo ""
echo "============================================================"
echo " SSSP: MPI + Hybrid  ($MPI_RANKS ranks x $OMP_NUM_THREADS threads)"
echo "============================================================"
mpirun -n $MPI_RANKS ./sssp_mpi graphs/fb_all.adj 0 1.0 5.0 10.0 50.0 100.0

# ═══════════════════════════════════════════════════════════════════════════════
#  LUBY'S ALGORITHM (MIS)
# ═══════════════════════════════════════════════════════════════════════════════

echo ""
echo "============================================================"
echo " MIS: Sequential + OpenMP  ($SLURM_NTASKS threads)"
echo "============================================================"
export OMP_NUM_THREADS=$SLURM_NTASKS
./mis graphs/fb_all.adj
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo ""
echo "============================================================"
echo " MIS: MPI + Hybrid  ($MPI_RANKS ranks x $OMP_NUM_THREADS threads)"
echo "============================================================"
mpirun -n $MPI_RANKS ./mis_mpi graphs/fb_all.adj
