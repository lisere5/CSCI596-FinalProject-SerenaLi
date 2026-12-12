#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=a40:1
#SBATCH --time=00:30:00
#SBATCH --output=sweep.out
#SBATCH --account=anakano_429

# Benchmark sweep: every policy x configuration x N x NHBIN.
# Run from the repo root.
#
#   Mini sweep (quick test, debug partition):
#     sbatch --partition=debug --time=00:10:00 slurm/sweep.sl mini
#   Full sweep:
#     sbatch slurm/sweep.sl
#
# Output: results/sweep_<mode>_<jobid>.csv (one row per policy per case),
# appended as it goes, so a timed-out job still keeps finished rows.

MODE=${1:-full}

module purge
module load gcc/13.3.0 cuda/12.6.3

set -e
gcc  -O2 -o gen_config src/gen_config.c -lm
nvcc -O2 -o pdf_bench  src/pdf_bench.cu
set +e

if [ "$MODE" = "mini" ]; then
  CONFIGS="random clustered lattice"
  NS="4096 8192"
  NHBINS="100 2000 12000 20000 50000"
  NREP=3
else
  CONFIGS="random clustered lattice"
  NS="4096 8192 16384 32768 65536"
  NHBINS="100 500 2000 8000 12000 20000 50000"
  NREP=5
fi
CPU_MAX_N=16384   # CPU reference check only for N <= this (CPU is O(N^2))

mkdir -p inputs results
OUT=results/sweep_${MODE}_${SLURM_JOB_ID:-local}.csv
./pdf_bench --header > "$OUT"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "mode=$MODE  output=$OUT"

for cfg in $CONFIGS; do
  for n in $NS; do
    pos=inputs/${cfg}_${n}.d
    ./gen_config "$cfg" "$n" "$pos"
    cpu=0; [ "$n" -le "$CPU_MAX_N" ] && cpu=1
    for nh in $NHBINS; do
      echo "== $cfg N=$n NHBIN=$nh"
      ./pdf_bench "$pos" "$nh" "$cfg" "$NREP" "$cpu" >> "$OUT" \
        || echo "FAILED: $cfg N=$n NHBIN=$nh"
    done
  done
done

# The real MD configuration from Assignment 6 (N = 16,384)
for nh in $NHBINS; do
  echo "== pos.d NHBIN=$nh"
  ./pdf_bench pos.d "$nh" posd "$NREP" 1 >> "$OUT" || echo "FAILED: pos.d NHBIN=$nh"
done

echo "done: $OUT"
grep -c ',ok,' "$OUT" | sed 's/^/ok rows: /'
grep -E 'MISMATCH|skipped' "$OUT" || true
