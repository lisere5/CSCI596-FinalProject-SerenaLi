#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --time=00:00:59
#SBATCH --output=pdf.out
#SBATCH -A anakano_429

# Run from the repo root: sbatch scripts/pdf.sl
# Build first:
#   gcc  -O2 -o pdf_cpu    src/pdf_cpu.c -lm
#   nvcc -O2 -o pdf_global src/pdf_global.cu

echo '##### CPU reference #####'
./pdf_cpu
echo '##### GPU: global atomics #####'
./pdf_global
