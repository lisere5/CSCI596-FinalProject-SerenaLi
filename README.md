# CUDA Histogramming Strategies for Pair-Distribution Functions

CSCI 596 final project, extending Assignment 6.

## Problem

Computing a pair distribution function (PDF) means binning all N(N−1)/2 pairwise distances
into a histogram. On a GPU the distance math is cheap; the bottleneck is **updating the
histogram**. Thousands of threads `atomicAdd` into the same bins, and those atomics
serialize. How bad the contention gets depends on the input: how particles are distributed
(random vs. clustered vs. lattice), how many there are, and how many bins the histogram has.

**Question:** Which histogramming strategy is fastest under which conditions, and can we
pick the right one automatically?

## Methods

Three CUDA kernels that compute the same histogram:

| Strategy | Idea | Trade-off |
|---|---|---|
| **Global atomics** (baseline) | Every pair does `atomicAdd` on one global histogram | Simple; high contention on popular bins |
| **Shared-memory, block-local** | Each block builds a private `__shared__` histogram, then merges into global once | Fast on-chip atomics; limited by shared-memory size (NHBIN) |
| **Two-pass** | Pass 1: each block writes its own partial histogram to global memory (no global atomics). Pass 2: a separate kernel reduces the partials | No global contention; extra memory + second kernel launch |

![How each strategy updates the histogram](docs/histogram_methods.svg)

*How each kernel gets pair distances into the histogram. Left: every thread does an atomic on the shared global bins. Middle: threads update a fast on-chip histogram, and each block merges into global once. Right: blocks write private partial histograms, and a second kernel sums them.*

### Experiments

- **Particle configurations:** random (uniform), clustered (Gaussian blobs), lattice (simple cubic / FCC),
  plus the real MD configuration `pos.d` (dense liquid/amorphous) as a reference point
- **Particle counts:** e.g., N = 4K → 64K+
- **Histogram sizes:** NHBIN from ~100 to ~10K+ (crossing the shared-memory capacity limit)
- **Correctness:** every GPU kernel is checked against the CPU reference (`src/pdf_cpu.c`)
- **Note on bin range:** bins run to R_max = |half-box diagonal|, but g(r) is only physically
  meaningful up to min(box)/2 (≈13.7 for `pos.d`). With NHBIN = 2000, ~40% of bins lie past
  that cutoff and receive few counts, which affects how contention is distributed.

### Strategy selector

From the benchmark results, build a simple rule-based selector that picks a kernel given
(N, NHBIN, configuration type / bin-occupancy statistics).

### Stretch goal: MPI + CUDA

Split the pair computation across multiple GPUs, then combine histograms with `MPI_Reduce`.
Measure strong and weak scaling. The starting point is `mpi/pi3.cu` (Assignment 6 Part II):
one MPI rank per node, one OpenMP thread per GPU, results combined with an MPI reduction.
For the PDF, the pair range is split instead of the π quadrature range, and NHBIN-length
histograms are reduced instead of a scalar.

## Expected Results (hypotheses)

- **Shared-memory** wins when NHBIN fits in shared memory, especially for **clustered and
  lattice** data where many pairs land in the same few bins (high global-atomic contention).
- **Global atomics** stay competitive for **random** data and large NHBIN, where updates are
  spread out and contention is low.
- **Two-pass** helps when contention is extreme or NHBIN is too large for shared memory,
  at the cost of extra memory traffic.
- **Multi-GPU** should scale close to linearly for large N, since pair work is O(N²) while
  the histogram reduction is only O(NHBIN).

## Status

- [x] Baseline: CPU reference + GPU global-atomic kernel (from Assignment 6)
- [ ] Configuration generators (random / clustered / lattice)
- [ ] Shared-memory kernel
- [ ] Two-pass kernel
- [ ] Benchmark sweep + plots
- [ ] Strategy selector
- [ ] (Stretch) MPI + CUDA multi-GPU version

**Baseline result** (N = 16,384, NHBIN = 2000, USC CARC):

| Version | Time (s) |
|---|---|
| CPU (`pdf_cpu.c`) | 5.78 |
| GPU global atomics (`pdf_global.cu`) | 0.23 |

## Repository Layout

```
src/pdf_cpu.c         CPU reference implementation
src/pdf_global.cu     GPU baseline: global atomics
docs/                 Figures used in this README
mpi/hypi_setdevice.cu MPI+CUDA template from the course
mpi/pi3.cu            MPI+OpenMP+CUDA π (A6 Part II; basis for the multi-GPU stretch goal)
scripts/pdf.sl        Slurm job script for the PDF runs (USC CARC)
scripts/pi3.sl        Slurm job script for pi3 (2 nodes × 2 GPUs)
results/              Benchmark outputs
pos.d                 Sample input: 16,384 atoms
original-as06/        Assignment 6 handout (as06.pdf) and g(r) plot
```

## Build & Run (USC CARC)

```bash
module load gcc cuda
gcc  -O2 -o pdf_cpu    src/pdf_cpu.c -lm
nvcc -O2 -o pdf_global src/pdf_global.cu
sbatch scripts/pdf.sl      # run from repo root; reads pos.d, writes pdf.d
```
