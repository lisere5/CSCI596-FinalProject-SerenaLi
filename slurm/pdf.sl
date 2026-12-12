#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --time=00:00:59
#SBATCH --output=pdf.out
#SBATCH -A anakano_429

# Run from the repo root: sbatch slurm/pdf.sl
# Build first:
#   gcc  -O2 -o pdf_cpu     src/pdf_cpu.c -lm
#   nvcc -O2 -o pdf_global  src/pdf_global.cu
#   nvcc -O2 -o pdf_global_timed src/pdf_global_timed.cu
#   nvcc -O2 -o pdf_shared  src/pdf_shared.cu
#   nvcc -O2 -o pdf_twopass src/pdf_twopass.cu

echo '##### CPU reference #####'
./pdf_cpu && mv pdf.d pdf_cpu.d
echo '##### GPU: global atomics #####'
./pdf_global && mv pdf.d pdf_global.d
echo '##### GPU: global atomics (kernel-timed copy) #####'
./pdf_global_timed
echo '##### GPU: shared-memory block-local #####'
./pdf_shared
echo '##### GPU: two-pass #####'
./pdf_twopass

# Correctness: max |g(r) difference| against the CPU reference
echo '##### Max |g(r) - g_cpu(r)| #####'
for f in pdf_global.d pdf_global_timed.d pdf_shared.d pdf_twopass.d; do
  paste pdf_cpu.d "$f" | awk -v f="$f" \
    '{d=$2-$4; if(d<0)d=-d; if(d>m)m=d} END{printf "%-20s %e\n", f, m}'
done
