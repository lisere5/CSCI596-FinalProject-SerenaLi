#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=a40:2
#SBATCH --time=00:10:00
#SBATCH --output=mpi_%j.out
#SBATCH --account=anakano_429

# Multi-GPU scaling runs for pdf_mpi (MPI + OpenMP + CUDA, one MPI rank per node,
# one OpenMP thread per GPU). The only argument is GPUs per node; the node count
# comes from Slurm. Run from the repo root:
#
#   1 GPU : sbatch --partition=debug --gpus-per-task=a40:1 --cpus-per-task=1 slurm/mpi_scaling.sl 1
#   2 GPUs: sbatch --partition=debug slurm/mpi_scaling.sl 2
#   4 GPUs: sbatch --nodes=2 slurm/mpi_scaling.sl 2          (2 nodes x 2 A40, gpu partition)
#
# Run the 1-GPU job first: later jobs compare their histograms with it bin for bin.
# Appends one row per run to results/mpi_scaling.csv.

GPN=${1:-2}
NODES=${SLURM_JOB_NUM_NODES:-1}
GPUS=$((NODES*GPN))
JOB=${SLURM_JOB_ID:-local}

module purge
module load usc
module load cuda

# Per-job build directory, so jobs running at the same time don't overwrite each other
B=build/$JOB
mkdir -p "$B" results/mpi_hist
set -e
gcc  -O2 -o "$B/gen_config" src/gen_config.c -lm
nvcc -O2 -Xcompiler -fopenmp src/pdf_mpi.cu -o "$B/pdf_mpi" \
     -I${OPENMPI_ROOT}/include -L${OPENMPI_ROOT}/lib -lmpi -lgomp
set +e

OUT=results/mpi_scaling.csv
[ -f "$OUT" ] || "$B/pdf_mpi" --header > "$OUT"
echo "nodes=$NODES gpus_per_node=$GPN gpus=$GPUS"
nvidia-smi --query-gpu=name --format=csv,noheader

run() {  # run <N> <NHBIN>
  local n=$1 nh=$2 pos="$B/random_$1.d"
  [ -f "$pos" ] || "$B/gen_config" random "$n" "$pos"
  local dump=results/mpi_hist/N${n}_nh${nh}_g${GPUS}.txt
  echo "== N=$n NHBIN=$nh GPUs=$GPUS"
  mpirun -bind-to none -n "$NODES" "$B/pdf_mpi" "$pos" "$nh" "$GPN" 5 "$dump" >> "$OUT" \
    || { echo "FAILED: N=$n NHBIN=$nh"; return; }
  local ref=results/mpi_hist/N${n}_nh${nh}_g1.txt
  if [ "$GPUS" -gt 1 ] && [ -f "$ref" ]; then
    cmp -s "$dump" "$ref" && echo "   histogram identical to 1-GPU run" \
                          || echo "   MISMATCH vs 1-GPU run"
  fi
}

# Strong scaling: fixed problem, more GPUs
for n in 131072 262144; do run $n 2000; done
run 262144 50000          # past the shared-memory limit (selector picks global atomics)

# Weak scaling: fixed pairs per GPU -> N grows with sqrt(GPUs), from 131072 on 1 GPU
NW=$(awk -v g=$GPUS 'BEGIN{printf "%d", 131072*sqrt(g)+0.5}')
[ "$NW" -ne 131072 ] && [ "$NW" -ne 262144 ] && run $NW 2000

rm -rf "$B"
echo "done: $OUT"
tail -n +2 "$OUT" | grep ",$GPUS,[a-z]*," || true
