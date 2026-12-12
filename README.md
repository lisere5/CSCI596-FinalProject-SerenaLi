# CUDA Histogramming Strategies for Pair-Distribution Functions

CSCI 596 final project, extending Assignment 6. See the [full report](report.md).

## Problem

Computing a pair distribution function (PDF) means binning all N(N−1)/2 pairwise distances
into a histogram. On a GPU the distance math is cheap; the bottleneck is **updating the
histogram**. Thousands of threads `atomicAdd` into the same bins, and those atomics
serialize. How bad the contention gets depends on the input: how particles are distributed
(random vs. clustered vs. lattice), how many there are, and how many bins the histogram has.

**Question:** Which histogramming strategy is fastest under which conditions, and can we
pick the right one automatically?

## Methods

Three CUDA kernels compute the same histogram with the same work layout (the Assignment 6
grid of 8×8 blocks of 16×16 threads), so only the histogram update differs:

| | Strategy | Where the histogram lives | Trade-off |
|---|---|---|---|
| **A** | **Global atomics** (Assignment 6 baseline) | One histogram in global memory; every pair does `atomicAdd` on it | Simple; heavy contention when there are few bins |
| **B** | **Shared memory, block-local** | One private `__shared__` copy per block, merged into global once | Fast on-chip atomics; histogram must fit in shared memory (≤ 25,344 bins on an A40) |
| **C** | **Two-pass** | One private copy per block in global memory (64 × NHBIN counters); a second kernel sums them | No contention between blocks; extra memory and a second kernel |

![How each strategy updates the histogram](docs/histogram_methods.svg)

*How each kernel gets pair distances into the histogram. Left: every thread does an atomic on the shared global bins. Middle: threads update a fast on-chip histogram, and each block merges into global once. Right: blocks write private partial histograms, and a second kernel sums them.*

## Experiments & Results

The full write-up, with all tables, figures, and analysis, is in **[report.md](report.md)**.

## Repository Layout

```
README.md
report.md                  Full project report
pos.d                      Input: the 16,384-atom MD configuration from Assignment 6
src/                       C / CUDA sources
  pdf_cpu.c                  CPU reference (Assignment 6, unchanged)
  pdf_global.cu              A. global atomics (Assignment 6, unchanged)
  pdf_global_timed.cu        A + CUDA-event kernel timing
  pdf_shared.cu              B. block-local shared-memory histograms
  pdf_twopass.cu             C. per-block partial histograms + reduction kernel
  pdf_bench.cu               Benchmark driver: A, B, C with runtime NHBIN, one CSV row per policy
  gen_config.c               Random / clustered / lattice inputs in pos.d format
  selector.h                 Strategy selector (header-only C) + spread estimate
  select_policy.c            CLI: select_policy <posfile> <nhbin> -> chosen policy
  pdf_mpi.cu                 Multi-GPU: MPI (nodes) + OpenMP (GPUs) + CUDA, MPI_Reduce
slurm/                     CARC job scripts (submit from the repo root)
  pdf.sl                     Correctness run: CPU, A, B, C on pos.d
  sweep.sl                   Benchmark sweep (A40) -> results/sweep_*.csv
  mpi_scaling.sl             Multi-GPU strong/weak scaling -> results/mpi_scaling.csv
analysis/                  Python, runs locally (CPU only)
  eval_selector.py           Scores the selector against a sweep -> results/selector_eval.csv
  plot_results.py            docs/figures/fig1-6 from the sweep
  plot_mpi.py                docs/figures/fig7-8 from results/mpi_scaling.csv
results/                   Measured data
  sweep_full_15933752.csv    Main sweep: 112 cases x 3 policies
  sweep_mini_15933540.csv    First small test sweep
  selector_eval.csv          Selector choice vs. measured best, per case
  mpi_scaling.csv            Multi-GPU runs on A40s
  mpi_debug_mixed_16033006.csv  2-node run, A40 + P100 (correctness / merge cost only)
  baseline_a6.txt            Assignment 6 timings
  logs/                      Slurm output of every run
docs/                      Figures and the strategy diagram
```

## Reproducing the results

Run every command from the repo root. Steps 1–3 run on USC CARC (they need `nvcc` and
an A40); steps 4–5 run on any machine with Python 3 + matplotlib and `gcc`. Each Slurm
script builds its own executables.

1. **Correctness check** (CPU, A, B, C on `pos.d`):
   ```bash
   sbatch slurm/pdf.sl                       # log: pdf.out; histograms: pdf_*.d
   ```
2. **Benchmark sweep** (112 cases × 3 kernels):
   ```bash
   sbatch slurm/sweep.sl                     # -> results/sweep_full_<jobid>.csv, log: sweep.out
   ```
3. **Multi-GPU runs.** Run the 1-GPU job first; later jobs compare their histograms with it.
   ```bash
   sbatch --partition=debug --gpus-per-task=a40:1 --cpus-per-task=1 slurm/mpi_scaling.sl 1   # 1 GPU
   sbatch --partition=debug slurm/mpi_scaling.sl 2                                            # 1 node x 2 A40
   sbatch --partition=debug --nodes=2 --gpus-per-task=1 --cpus-per-task=1 slurm/mpi_scaling.sl 1   # 2 nodes x 1 GPU
   ```
   Each run appends rows to `results/mpi_scaling.csv` (logs: `mpi_<jobid>.out`). On
   `debug` the 2-node job gets an A40 and a P100, so its rows are for correctness and
   merge cost only; `plot_mpi.py` skips mixed-GPU rows.
4. **Score the selector** (rebuilds every input and runs `src/selector.h` on it):
   ```bash
   python3 analysis/eval_selector.py results/sweep_full_<jobid>.csv   # -> results/selector_eval.csv
   ```
5. **Make the figures** (run after step 4: `plot_results.py` reads `selector_eval.csv`):
   ```bash
   python3 analysis/plot_results.py results/sweep_full_<jobid>.csv results/selector_eval.csv   # -> docs/figures/fig1-6
   python3 analysis/plot_mpi.py results/mpi_scaling.csv                                       # -> docs/figures/fig7-8
   ```
   Both scripts also print the numbers quoted in the Results section.

**Where results live:**
- `results/`: measured data. The run used in this README is `sweep_full_15933752.csv`; the
  multi-GPU runs are in `mpi_scaling.csv`, and the 2-node A40 + P100 run in
  `mpi_debug_mixed_16033006.csv`.
- `results/logs/`: Slurm output of every run (`pdf*.out`, `sweep.out`, `mpi_*.out`). New
  jobs write their logs to the repo root.
- `docs/figures/`: the figures used in this README and in `report.md`.

## Build & Run (USC CARC)

```bash
module load gcc cuda
gcc  -O2 -o pdf_cpu     src/pdf_cpu.c -lm
nvcc -O2 -o pdf_global  src/pdf_global.cu
nvcc -O2 -o pdf_global_timed src/pdf_global_timed.cu
nvcc -O2 -o pdf_shared  src/pdf_shared.cu     # add -DNHBIN=... to change bin count
nvcc -O2 -o pdf_twopass src/pdf_twopass.cu
sbatch slurm/pdf.sl   # run from repo root; reads pos.d and writes pdf_*.d
```

Run the standalone check with fresh output files and confirm each executable succeeds.
The script can reuse an existing histogram if an executable fails. The legacy CPU and
global-atomic executables also lack the benchmark driver’s clamp for a distance exactly
at the histogram’s upper edge.

### Benchmark sweep

```bash
sbatch --partition=debug --time=00:10:00 slurm/sweep.sl mini   # quick test (35 planned cases)
sbatch slurm/sweep.sl                                          # full sweep
```

The script builds `gen_config` and `pdf_bench` itself (pinned `gcc/13.3.0`, `cuda/12.6.3`),
generates inputs into `inputs/`, and appends one CSV row per policy per case to
`results/sweep_<mode>_<jobid>.csv`. Columns: config, N, NHBIN, policy, status
(`ok` / `MISMATCH` / `skipped_shmem`), median/min/max kernel ms, bins that differ from global
atomics (should be 0), CPU count difference (N ≤ 16K; small nonzero values are bin-edge
rounding; this column sums absolute per-bin count differences), `eff_bins` (how many bins the pairs are effectively spread over; low = high
contention), `max_bin_frac`, and GPU name.

### Strategy selector

```
1. NHBIN x 4 B fits in shared memory (A40: <= ~25K bins)  ->  shared
2. else spread = effective bins / NHBIN < 0.1               ->  twopass  (spiky, e.g. lattice)
3. else                                                     ->  global   (evenly spread)
```

`spread` is estimated before the run from 20,000 randomly sampled pairs (~0.2 ms on a laptop
CPU at N = 64K), using the same distance/bin math as the kernels. Rule 1 needs no sampling.

```bash
gcc -O2 -o select_policy src/select_policy.c -lm
./select_policy pos.d 50000                 # policy=global spread=0.5608 ...
python3 analysis/eval_selector.py results/sweep_full_15933752.csv
```

### Multi-GPU (MPI + OpenMP + CUDA)

Uses the course's build recipe (`module load usc cuda`, `nvcc -Xcompiler -fopenmp ... -lmpi -lgomp`);
the job script builds everything itself. Run the 1-GPU job first (it is the reference):

```bash
sbatch --partition=debug --gpus-per-task=a40:1 --cpus-per-task=1 slurm/mpi_scaling.sl 1
sbatch --partition=debug slurm/mpi_scaling.sl 2      # 1 node x 2 GPUs
sbatch --nodes=2 slurm/mpi_scaling.sl 2              # 2 nodes x 2 GPUs (gpu partition)
```
