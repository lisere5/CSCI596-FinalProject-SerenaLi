# CUDA Histogramming Strategies for Pair-Distribution Functions

CSCI 596 Final Project

## 1. Introduction

This project extends Assignment 6, which computes a pair distribution function on a GPU by updating one global histogram with atomic operations. I compared that approach with two alternative ways of building the histogram, measured their time under different conditions, and used those results to write an algorithm selector that chooses the right strategy.

The pair distribution function g(r) measures how particle density varies with distance from a typical particle. It is a standard way to characterize the structure of liquids, glasses, and crystals from molecular dynamics data. Computing it means binning all N(N−1)/2 pairwise distances into a histogram, so the work grows as N squared. The distance range for the histogram is split into NHBIN equal slices of width Δr, so more bins give a finer resolution in r. The bottleneck in this calculation is updating the histogram: thousands of threads increment the same counters, and atomic updates to the same address serialize.

With the Assignment 6 code as a baseline, I implemented the following:

1. Wrote two alternative CUDA kernels: a shared-memory histogram per block and a two-pass histogram with a separate reduction kernel.
2. Wrote a benchmark driver and a generator for random, clustered, and lattice particle configurations, and timed all three kernels (including Assignment 6 as a baseline) over 112 combinations of configuration, particle count, and histogram size on an NVIDIA A40 on USC CARC.
3. Built a rule-based selector from the measurements that picks a kernel from the histogram size and a quick sample of the input.
4. Extended the computation to multiple GPUs with MPI + OpenMP + CUDA.

## 2. Methodology

All three kernels compute the same histogram with the same work layout, so only the histogram update differs. As in Assignment 6, the pair grid is tiled over 8×8 thread blocks of 16×16 threads. Each thread loops over its pairs, computes the minimum-image distance in a periodic box, and increments bin ⌊r / Δr⌋.

| Algorithm | Where the histogram lives | How bins are updated | How results are merged |
| --- | --- | --- | --- |
| A. Global atomics (Assignment 6 baseline) | One histogram in global memory | `atomicAdd` on global memory for every pair | No merge needed |
| B. Shared memory, block-local | One private copy per block in on-chip `__shared__` memory (one 32-bit counter per bin, 4 B) | `atomicAdd` on shared memory, so only threads in the same block compete for each counter | Each block adds its copy into the global histogram once, one thread per bin |
| C. Two-pass | One private copy per block in global memory (64 blocks, each with its own NHBIN counters, so 64 × NHBIN counters in total) | `atomicAdd` on the block's own slice, so no contention between blocks | A second kernel sums the 64 slices, one thread per bin (coalesced reads) |

B is limited by shared-memory size. The A40 allows 48 KB per block by default and 99 KB (101,376 B) when the kernel opts in with `cudaFuncSetAttribute`, so B runs up to 25,344 bins (101,376 B ÷ 4 B per bin). A and C ran at every tested NHBIN. C zeroes and reads 64 partial histograms.

**Strategy selector**

The selector (`src/selector.h`) runs on the CPU before any kernel is launched and applies two rules, derived from the benchmark data, in order:

1. If the histogram fits in shared memory (NHBIN × 4 B ≤ the GPU's opt-in limit), use B.
2. Otherwise, the selector first samples the input, then chooses between A and C:
   - **Sample:** pick 20,000 random atom pairs, compute their distances and bins with the same arithmetic as the kernels, and count how many land in each bin. This takes about 0.2 ms and does not grow with N.
   - **Measure the spread:** effective bins = 1 / Σ p², where p is the fraction of pairs in each bin (Σ p² is estimated from how often two sampled pairs share a bin). Spread = effective bins / NHBIN: near 1 means pairs are spread evenly over the bins, near 0 means they pile into a few.
   - **Decide:** if the spread is below 0.1 (a spiky histogram, where global atomics collide), use C; otherwise use A.

   Rule 1 needs no sample, so sampling happens only when the histogram is too large for shared memory.

**Multi-GPU**

`src/pdf_mpi.cu` follows the MPI + OpenMP + CUDA layout: one MPI rank per node and one OpenMP thread per GPU (`cudaSetDevice`).

- Each GPU takes a contiguous range of rows i, sized so every GPU gets the same number of pairs (row i holds N−1−i pairs).
- The kernel uses the algorithm the selector picks.
- Each OpenMP thread copies its GPU's histogram into its own host array, the rank sums them, and `MPI_Reduce` sums the ranks onto rank 0. Counters are 64-bit after the GPU, so N can exceed the 32-bit limit of about 92,000 particles.

## 3. Experiment Setup

The single-GPU sweep used an NVIDIA A40 on USC CARC’s Discovery cluster with CUDA 12.6.3 and GCC 13.3.0.

| Parameter | Values |
| --- | --- |
| Particle configurations | • Random (uniform)<br>• Clustered (8 Gaussian blobs, σ = 1.0)<br>• Lattice (simple cubic with random vacancies)<br>• `pos.d` (the MD configuration from Assignment 6) |
| Particle counts N | 4,096; 8,192; 16,384; 32,768; 65,536; 16,384 (from `pos.d`) |
| Histogram sizes NHBIN | 100; 500; 2,000; 8,000; 12,000; 20,000; 50,000 |
| Density and box | Particles have the same density as what is in `pos.d` (16,384 atoms in a 27.36³ box), so the simulation box grows with N. Bins cover distances from 0 to half the box diagonal, which is the largest possible separation |
| Sweep size | 112 cases (3 generated configurations × 5 N × 7 NHBIN, plus `pos.d` × 7 NHBIN), with A and C in all 112 cases and B in the 96 cases where it fit |

`src/gen_config.c` generates the inputs deterministically from a fixed seed. B is skipped whenever NHBIN > 25,344; in this sweep that is only NHBIN = 50,000, where the histogram (200 KB) exceeds the 99 KB limit.

**Benchmark procedure** (`src/pdf_bench.cu`, `slurm/sweep.sl`):

- **Time range:** the timer starts just before the histogram is zeroed and stops when the last kernel finishes, timed with CUDA events. Copying input data and starting CUDA are excluded.
- **Repeats:** one untimed warm-up, then 5 timed runs; the median is reported. Every repeat was within 4% of its median.
- **Correctness:** to confirm the faster kernels still give the right answer, each case compares the GPU histograms that ran, bin for bin. For N ≤ 16,384 it also compares them with the integer-count CPU reference in `src/pdf_bench.cu`.
- **Selector evaluation:** for each case, the selector's pick is checked against the algorithm that actually ran fastest, and the total time of its picks is compared with the best possible (`analysis/eval_selector.py`).

**Multi-GPU runs** (`slurm/mpi_scaling.sl`, median of 5 runs after a warm-up, timed with `MPI_Wtime` from a barrier to the end of the reduction):

- **Strong scaling:** N = 131,072 and 262,144 at NHBIN = 2,000 (algorithm B), and N = 262,144 at NHBIN = 50,000 (algorithm A), on 1 and 2 A40s.
- **Weak scaling:** N = 131,072 × √GPUs, which keeps the pairs per GPU fixed.
- **Across nodes:** the two-node A40 jobs (2 nodes × 1 A40 and 2 nodes × 2 A40) waited in the GPU partition's queue for over a day without starting, so I ran the two-node test as 2 nodes × 1 GPU on the `debug` partition instead. Debug has only one A40 node, so the second node ran on a Tesla P100. Because the two GPUs differ in speed, this run is used for correctness and communication cost only, not for timing.

## 4. Results

The measured data are available in the [full sweep CSV](results/sweep_full_15933752.csv), the [A40 scaling CSV](results/mpi_scaling.csv), and the [mixed-GPU CSV](results/mpi_debug_mixed_16033006.csv).

### 4.1 Correctness

The GPU algorithms that ran agreed bin for bin in all 112 cases. The largest CPU–GPU difference was about 0.034% of pairs, measured as half the sum of absolute per-bin count differences divided by the pair total. Small differences are consistent with floating-point rounding near bin edges. Every multi-GPU histogram with a 1-GPU reference matched it bin for bin, and every MPI run counted N(N−1)/2 pairs.

### 4.2 Runtime

Shared memory (B) was the fastest algorithm in all 96 cases where its histogram fit (NHBIN ≤ 20,000). Its lead over global atomics depends on NHBIN, not on the configuration. The following table contains a summary of the results, and times are kernel times at N = 16,384, given as the range over the four configurations:

| NHBIN | A (ms) | B (ms) | C (ms) | Speedup of B over A (all N) | Speedup of B over C (all N) |
| --- | --- | --- | --- | --- | --- |
| 100 | 26.7–36.9 | 3.0 | 3.6–4.3 | 8.9–12.5× | 1.2–2.1× |
| 500 | 21.3–34.2 | 3.0 | 3.6–6.0 | 7.1–12.3× | 1.2–2.0× |
| 2,000 | 15.9–21.3 | 3.0 | 5.5–7.1 | 3.9–7.1× | 1.4–2.4× |
| 8,000 | 6.3–7.5 | 4.3–4.4 | 6.0–7.1 | 1.3–3.3× | 1.2–2.1× |
| 12,000 | 6.1–7.3 | 4.3–4.4 | 5.7–6.9 | 1.2–2.9× | 1.2–2.0× |
| 20,000 | 5.8–6.8 | 4.2–4.4 | 5.4–6.6 | 1.1–2.6× | 1.1–1.9× |

![Kernel time against NHBIN](docs/figures/fig1_time_vs_nhbin.png)

*Figure 1. Kernel time against NHBIN for each algorithm and configuration. The shaded region is where the histogram no longer fits in shared memory.*

![Speedup of B over A](docs/figures/fig2_shared_speedup.png)

*Figure 2. Speedup of shared memory (B) over global atomics (A), computed as A's time divided by B's time, against NHBIN at N = 16,384.*

### 4.3 Speed Analysis

#### 4.3.1 How often threads collide depends on the number of bins

Dividing time by the number of pairs removes the N² growth and gives the cost of one histogram update (Figure 3).

- **Global atomics (A)** costs about 250 ps per pair at 100 bins and 40 ps at 50,000 bins, and the curve is the same for every N.
  - When two threads update the same counter at the same time, the GPU processes them one after the other. With 100 bins, the thousands of threads running at once share only 100 counters, so most updates wait. From 100 to 500 bins the cost stays flat, because nearly every update still collides. Beyond 500 bins, more bins make collisions less likely, so the cost drops steeply up to about 8,000 bins. Beyond that, collisions are rare and the cost levels off near 40 ps.
- **Shared memory (B)** costs about 23 ps per pair, rising to about 36 ps at N ≥ 16,384 with large histograms.
  - The jump to 36 ps only happens when N ≥ 16,384, and the larger N is, the fewer bins it takes to trigger it (500 bins at N = 65,536).
- **Two-pass (C)** costs 28–52 ps per pair up to 20,000 bins (right panel of Figure 3).
  - The blocks never collide, so the number of bins matters mainly through the L2 cache. From 100 to 2,000 bins, the cost rises from 28 to 52 ps, for reasons not identified. At 50,000 bins the cost jumps to 63–79 ps for random and clustered input, but not for the lattice (39 ps). A likely cause, not verified: the 64 partial histograms (12.8 MB) no longer fit in the A40's 6 MB L2 cache, while the lattice's few hundred busy bins stay cached.

**The configuration barely matters:** The lattice concentrates its pairs into about 9× fewer effective bins than random data (129 vs. 1,131 at N = 8,192, NHBIN = 2,000), yet A runs at nearly the same speed on both (5.3 vs. 5.0 ms).

![Time per pair against NHBIN](docs/figures/fig3_cost_per_pair.png)

*Figure 3. Time per pair against NHBIN for each algorithm and random input.*

#### 4.3.2 Past the shared-memory limit, the input's distribution decides between A and C

At NHBIN = 50,000 only A and C can run. The faster algorithm depends on how evenly the pairs spread over the bins (effective bins / NHBIN):

| Configuration | Spread | Faster algorithm | Margin |
| --- | --- | --- | --- |
| Random | 0.56 | A (global) | 1.5–1.7× |
| Clustered | 0.64–0.70 | A (global) | 1.9–2.2× |
| `pos.d` | 0.56 | Tie | C 1.5% faster |
| Lattice | 0.002–0.01 | C (two-pass) | 1.4× at N = 4,096, tie at N = 65,536 |

With evenly spread pairs, collisions among 50,000 bins are rare, so C's extra work (zeroing and summing 64 × 50,000 partial counters, 12.8 MB) costs more than the collisions it avoids. A lattice puts most pairs into a few hundred bins, where A's atomics collide and C's block-private copies help.

![Speedup of A over C at 50,000 bins](docs/figures/fig5_beyond_limit.png)

*Figure 4. Speedup of A (global atomics) over C (two-pass), computed as C's time divided by A's time, at NHBIN = 50,000, one line per configuration. Above 1, A is faster; below 1, C is faster.*

### 4.4 Strategy selector

The selector picked the fastest algorithm in 111 of 112 cases:

| Strategy | Total time including any sampling | Relative to best possible |
| --- | --- | --- |
| Best possible (fastest per case) | 2,011.5 ms | 1.00× |
| Simple rule (shared if it fits, else global) | 2,014.0 ms | 1.00× |
| Advanced rule (selector, with 0.22 ms sampling per case) | 2,015.1 ms | 1.00× |
| Always two-pass (C) | 2,721.6 ms | 1.35× |
| Always global atomics (A, Assignment 6) | 7,187.1 ms | 3.57× |

Picking the right algorithm saves 3.6× over the Assignment 6 approach.

**How the selector was scored:** `analysis/eval_selector.py` rebuilds every sweep input (the generator is deterministic), runs the selector on it, and looks up the measured GPU time of the algorithm it chose. The sampling cost of the advanced rule is 0.22 ms for 20,000 sampled pairs. This was measured once on a laptop CPU at N = 65,536. Because the sample size is fixed, this cost does not grow with N, so it was added to every case where the advanced rule samples.

**Simple Rule:** This rule uses B whenever the histogram fits in shared memory (96 of the 112 cases) and A otherwise. With it, the total time over all 112 cases drops from 7,187 ms (always A) to 2,014 ms. That is only 2.5 ms slower than the best possible total of 2,011.5 ms, which you would get by picking the fastest algorithm in every case.

**Advanced Rule:** This rule picks B whenever the histogram fits in shared memory, like the simple rule. Otherwise it samples 20,000 pairs to see how evenly they spread over the bins, then picks C for a spiky histogram and A for a more evenly spread one. Its total is 2,015.1 ms, 1.1 ms slower than the simple rule, because sampling costs more time than it saves.

| Input | Cases | Spread | Advanced rule picks | Fastest | Kernel time saved vs. the simple rule (always A here) | Sampling cost (0.22 ms per case) | Net gain of the advanced rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 5 (one per N) | 0.56–0.58 | A | A | 0 ms | 1.10 ms | −1.10 ms |
| Clustered | 5 (one per N) | 0.65–0.70 | A | A | 0 ms | 1.10 ms | −1.10 ms |
| `pos.d` | 1 | 0.56 | A | C, by 1.5% | 0 ms | 0.22 ms | −0.22 ms |
| Lattice | 5 (one per N) | 0.002–0.010 | C | C | 2.39 ms | 1.10 ms | +1.29 ms |
| **All 16 cases** | **16** | | | | **2.39 ms** | **3.52 ms** | **−1.13 ms** |

The advanced rule helps only on the lattice, where it picks C instead of A; on every other input it picks A, the same as the simple rule. Summed over all 16 cases, it loses 1.13 ms.

- Caveat: The sampling cost was timed on a laptop, not on the CARC host.

### 4.5 Multi-GPU scaling

| N | NHBIN | Algorithm | 1 GPU | 2 GPUs (1 node) | Speedup |
| --- | --- | --- | --- | --- | --- |
| 131,072 | 2,000 | B | 283.1 ms | 141.0 ms | 2.01× |
| 262,144 | 2,000 | B | 1,132.3 ms | 565.8 ms | 2.00× |
| 262,144 | 50,000 | A | 1,352.3 ms | 687.2 ms | 1.97× |

- **Weak scaling:** N = 131,072 on 1 GPU took 283.1 ms and N = 185,364 on 2 GPUs took 283.6 ms, which is 99.8% efficiency.
- **Estimated merge time** was 0.007–0.22 ms for the two-GPU runs on one node and 0.03–0.34 ms across two nodes, under 0.1% of the step. The MPI driver estimates this cost by subtracting the slowest rank’s compute duration from the longest full step duration.
- **Load balance:** equal pairs per GPU did not give equal time. At N = 262,144 the first GPU finished in 330 ms and the second in 566 ms (Figure 6). The last GPU's rows form a triangle, so blocks below the diagonal of the 8×8 grid sit idle and the busiest block sets the time.

![Multi-GPU strong and weak scaling](docs/figures/fig7_mpi_scaling.png)

*Figure 5. Strong scaling (left) and weak scaling (right) on A40s.*

![Per-GPU kernel time](docs/figures/fig8_mpi_balance.png)

*Figure 6. Fastest and slowest GPU kernel time in the 2-GPU run.*

**Two nodes (2 nodes × 1 GPU, `debug` partition).** Rank 0 ran on an A40 and rank 1 on a Tesla P100 (see Section 3), each on its own node, with the histograms combined by `MPI_Reduce` over the network.

| N | NHBIN | Algorithm | Step time | Rank 0 kernel (A40) | Rank 1 kernel (P100) | Same rows on an A40 (1-node run) | Merge across nodes | Matches 1-GPU histogram |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 131,072 | 2,000 | B | 237.5 ms | 83.0 ms | 237.5 ms | 141.0 ms | 0.03 ms | Yes |
| 262,144 | 2,000 | B | 948.1 ms | 331.7 ms | 948.0 ms | 565.7 ms | 0.05 ms | Yes |
| 262,144 | 50,000 | A | 1,114.8 ms | 406.3 ms | 1,114.3 ms | 686.8 ms | 0.34 ms | Yes |
| 185,364 | 2,000 | B | 474.4 ms | 165.8 ms | 474.3 ms | 283.6 ms | 0.04 ms | This size was not run on 1 GPU. Pair total N(N−1)/2 is correct. |

- **Correct across nodes:** every histogram with a 1-GPU reference matched it bin for bin.
- **Merging over the network is cheap:** 0.03–0.34 ms, under 0.1% of the step, about the same as on one node.
- **Slower GPU sets the time:** on the same rows, the P100 took 1.6–1.7× longer than the second A40 in the 1-node run, and the A40 sat idle for the rest of the step. The run is still faster than one A40 alone (237.5 vs. 283.1 ms at N = 131,072), but with unequal GPUs this is not a scaling result.

## 5. Limitations and Conclusion

**Limitations**

- **Single-GPU sweep on one GPU model.** The 25,344-bin limit and measured crossover points are specific to the A40.
- **Fixed launch layout.** All kernels used the Assignment 6 grid of 8×8 blocks of 16×16 threads, fewer blocks than the A40's 84 streaming multiprocessors. A larger grid would change absolute times.
- **No same-GPU multi-node timing.** I was not able to run the 2-node A40 jobs after a day of waiting, and the run that did mixed an A40 with a P100. This only shows correctness and merge cost, but not scaling.
- **Unverified explanations.** I was unable to verify the cause of B's slowdown at large N (less L1 cache) and C's jump at 50,000 bins.
- **Narrow selector test.** The threshold was chosen and evaluated on the same sweep, with four input types and one histogram size past the limit, and its sampling cost was timed on a laptop. No input with a spread near the 0.1 threshold was tested.

**Conclusion.** This project asked which histogramming strategy is fastest under which conditions, whether the choice can be automated, and how the computation scales across GPUs.

1. **The number of bins decides.** Shared memory is fastest whenever the histogram fits, up to 12× faster than the Assignment 6 kernel, because collisions stay inside one block and on chip. Past the limit, global atomics win on evenly spread histograms and two-pass only on spiky ones.
2. **The choice can be automated cheaply.** A two-rule selector picks the fastest kernel in 111 of 112 cases and captures the full 3.6× saving. Almost all of it comes from the first rule, which needs only NHBIN and the GPU's shared-memory size.
3. **The computation scales across GPUs.** Splitting pairs across GPUs gave 2.0× on two A40s and 99.8% weak-scaling efficiency, and combining histograms cost under 0.1% of the step, even over the network between two nodes.
