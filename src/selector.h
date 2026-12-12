/*----------------------------------------------------------------------
selector.h: picks a histogramming policy (global / shared / twopass)
for a pair-distribution computation. Plain C, header-only, so it can be
used from the host side of a .cu file or from a CPU-only tool.

Rules (derived from results/sweep_full_15933752.csv, NVIDIA A40):

  1. If the whole histogram fits in one block's shared memory
     (NHBIN * 4 bytes <= shmem_limit), use SHARED.
     -> won all 96 such cases in the sweep (1.1x - 12x over global).

  2. Otherwise choose between GLOBAL and TWOPASS by how evenly the
     pairs spread over the bins ("spread" = effective bins / NHBIN):
       spread <  SELECT_SPREAD_THRESHOLD  -> TWOPASS  (spiky histogram,
            e.g. a lattice: pairs pile into a few hundred bins, so global
            atomics collide; two-pass keeps those collisions block-local)
       spread >= SELECT_SPREAD_THRESHOLD  -> GLOBAL   (even histogram:
            global atomics rarely collide, and two-pass would pay to zero
            and reduce 64 x NHBIN partial bins for nothing)
     In the sweep at NHBIN = 50000: lattice spread 0.002-0.01 (two-pass
     won), random/clustered/pos.d spread 0.56-0.70 (global won, except a
     1.5% tie on pos.d). Any threshold between ~0.01 and ~0.5 separates
     them; 0.1 sits in the gap.

"Spread" is estimated before the run from a random sample of pairs,
using the same distance/bin math as the kernels:
    effective bins = 1 / sum_b p_b^2
with sum_b p_b^2 estimated without bias by the pair-collision count
sum_b c_b (c_b - 1) / (K (K - 1)) over K sampled pairs.
Rule 1 needs no sampling, so the estimate is only computed when needed.
----------------------------------------------------------------------*/
#ifndef SELECTOR_H
#define SELECTOR_H

#include <stdlib.h>
#include <math.h>

typedef enum {POLICY_GLOBAL = 0, POLICY_SHARED = 1, POLICY_TWOPASS = 2} policy_t;
static const char *policy_name[] = {"global","shared","twopass"};

#define SELECT_SPREAD_THRESHOLD 0.1
#define SELECT_NSAMPLE          20000      /* pairs sampled for the spread estimate */
#define A40_SHMEM_OPTIN_BYTES   101376     /* A40 max shared memory per block (99 KB) */

/* Does the histogram fit in shared memory? (rule 1) */
static inline int shmem_fits(int nhbin, size_t shmem_limit) {
  return (size_t)nhbin*sizeof(unsigned int) <= shmem_limit;
}

/* splitmix64: small, portable PRNG so estimates are reproducible everywhere */
static inline unsigned long long sel_next(unsigned long long *s) {
  unsigned long long z = (*s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27))*0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline float sel_SignR(float v,float x) {if (x > 0) return v; else return -v;}

/* Estimate spread = (effective bins)/NHBIN in (0,1] from nsample random pairs.
   r: 3n coordinates, al: box lengths. Returns -1 on allocation failure. */
static inline double estimate_spread(const float *r, int n, const float *al, int nhbin,
                                     int nsample, unsigned long long seed) {
  float alth[3];
  for (int a=0; a<3; a++) alth[a] = 0.5f*al[a];
  float rhmax = sqrtf(alth[0]*alth[0]+alth[1]*alth[1]+alth[2]*alth[2]);
  float drh = rhmax/nhbin;

  unsigned int *c = (unsigned int*)calloc(nhbin,sizeof(unsigned int));
  if (!c) return -1;
  unsigned long long s = seed;
  for (int k=0; k<nsample; k++) {
    int i, j;
    do {
      i = (int)(sel_next(&s) % (unsigned long long)n);
      j = (int)(sel_next(&s) % (unsigned long long)n);
    } while (i == j);
    float rij = 0.0f;
    for (int a=0; a<3; a++) {
      float dr = r[3*i+a]-r[3*j+a];
      dr = dr-sel_SignR(alth[a],dr-alth[a])-sel_SignR(alth[a],dr+alth[a]);
      rij += dr*dr;
    }
    int ih = (int)(sqrtf(rij)/drh);
    c[ih < nhbin ? ih : nhbin-1]++;
  }

  double coll = 0;  /* sum c(c-1): number of ordered same-bin sample pairs */
  for (int ih=0; ih<nhbin; ih++) coll += (double)c[ih]*(c[ih] > 0 ? c[ih]-1 : 0);
  free(c);
  if (coll == 0) return 1.0;  /* no two samples shared a bin: as even as we can tell */
  double sum_p2 = coll/((double)nsample*(nsample-1));
  double spread = (1.0/sum_p2)/nhbin;
  return spread > 1.0 ? 1.0 : spread;
}

/* The selector. spread is only used when the histogram does not fit
   in shared memory; pass a negative value if it was not computed. */
static inline policy_t select_policy(int nhbin, size_t shmem_limit, double spread) {
  if (shmem_fits(nhbin,shmem_limit)) return POLICY_SHARED;
  return (spread >= 0 && spread < SELECT_SPREAD_THRESHOLD) ? POLICY_TWOPASS : POLICY_GLOBAL;
}

#endif
