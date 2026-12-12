/*----------------------------------------------------------------------
pdf_bench.cu: benchmark driver for the three histogramming policies.

Usage: pdf_bench <posfile> <nhbin> <label> [nrep=5] [cpucheck=0]
       pdf_bench --header          (prints the CSV header and exits)

Reads one configuration, then for each policy (global, shared, twopass)
does 1 untimed warm-up + nrep timed runs, and prints one CSV row with
the median/min/max kernel time. Policies are checked against each other
(must agree bin-for-bin), and optionally against a CPU histogram.

The kernels are the ones in pdf_global.cu / pdf_shared.cu /
pdf_twopass.cu, with two changes so they can be swept fairly:
  - NHBIN is a runtime argument (__constant__ DNHBIN) instead of #define
  - all three use 32-bit unsigned integer counters (exact for any
    N with N(N-1)/2 < 2^32, i.e. N <= 92,681)
Launch shape is the same as Assignment 6: 8x8 blocks of 16x16 threads.

Shared-memory policy: the histogram must fit in one block's shared memory.
Beyond the default 48 KB, the kernel opts in to the device's maximum
(prop.sharedMemPerBlockOptin, ~99 KB on an A40, i.e. ~25,000 bins).
Larger NHBIN cannot run this policy and is reported as skipped_shmem.

Timed region per run = zeroing the histogram(s) + kernel(s), i.e. the
full cost of producing one histogram on the device. Host<->device
copies and CUDA start-up are excluded.
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda.h>

#define GRID_X  8
#define GRID_Y  8
#define BLOCK_X 16
#define BLOCK_Y 16
#define NBLOCKS (GRID_X*GRID_Y)

__constant__ float DALTH[3];
__constant__ int   DN;
__constant__ float DDRH;
__constant__ int   DNHBIN;

__device__ float d_SignR(float v,float x) {if (x > 0) return v; else return -v;}

/* Bin index of pair (i,j): same math as Assignment 6, plus a clamp */
__device__ __forceinline__ int pair_bin(const float *r,int i,int j) {
  float rij = 0.0;
  for (int a=0; a<3; a++) {
    float dr = r[3*i+a]-r[3*j+a];
    dr = dr-d_SignR(DALTH[a],dr-DALTH[a])-d_SignR(DALTH[a],dr+DALTH[a]);
    rij += dr*dr;
  }
  int ih = sqrt(rij)/DDRH;
  return ih < DNHBIN ? ih : DNHBIN-1;
}

/* Block (bx,by) handles i in slice bx and j in slice by (as in A6) */
#define TILE_BOUNDS                                                    \
  int iBegin = (DN/gridDim.x)*blockIdx.x;                              \
  int iEnd   = (blockIdx.x == gridDim.x-1) ? DN : (DN/gridDim.x)*(blockIdx.x+1); \
  int jBegin = (DN/gridDim.y)*blockIdx.y;                              \
  int jEnd   = (blockIdx.y == gridDim.y-1) ? DN : (DN/gridDim.y)*(blockIdx.y+1);

/* Policy 1: global atomics */
__global__ void k_global(const float *r,unsigned int *nhis) {
  TILE_BOUNDS
  for (int i=iBegin+threadIdx.x; i<iEnd; i+=blockDim.x)
    for (int j=jBegin+threadIdx.y; j<jEnd; j+=blockDim.y)
      if (i<j) atomicAdd(&nhis[pair_bin(r,i,j)],1u);
}

/* Policy 2: block-local shared-memory histogram, merged once per block */
__global__ void k_shared(const float *r,unsigned int *nhis) {
  extern __shared__ unsigned int shist[];
  int tid = threadIdx.y*blockDim.x+threadIdx.x;
  int nthreads = blockDim.x*blockDim.y;
  for (int ih=tid; ih<DNHBIN; ih+=nthreads) shist[ih] = 0;
  __syncthreads();
  TILE_BOUNDS
  for (int i=iBegin+threadIdx.x; i<iEnd; i+=blockDim.x)
    for (int j=jBegin+threadIdx.y; j<jEnd; j+=blockDim.y)
      if (i<j) atomicAdd(&shist[pair_bin(r,i,j)],1u);
  __syncthreads();
  for (int ih=tid; ih<DNHBIN; ih+=nthreads)
    if (shist[ih] > 0) atomicAdd(&nhis[ih],shist[ih]);
}

/* Policy 3, pass 1: each block fills its own slice of partial[] */
__global__ void k_partial(const float *r,unsigned int *partial) {
  unsigned int *myhist = partial+(size_t)(blockIdx.y*gridDim.x+blockIdx.x)*DNHBIN;
  TILE_BOUNDS
  for (int i=iBegin+threadIdx.x; i<iEnd; i+=blockDim.x)
    for (int j=jBegin+threadIdx.y; j<jEnd; j+=blockDim.y)
      if (i<j) atomicAdd(&myhist[pair_bin(r,i,j)],1u);
}

/* Policy 3, pass 2: one thread per bin sums the slices (no atomics) */
__global__ void k_reduce(const unsigned int *partial,int nblocks,unsigned int *nhis) {
  int ih = blockIdx.x*blockDim.x+threadIdx.x;
  if (ih >= DNHBIN) return;
  unsigned int sum = 0;
  for (int b=0; b<nblocks; b++) sum += partial[(size_t)b*DNHBIN+ih];
  nhis[ih] = sum;
}

/*--------------------------------------------------------------------*/

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); exit(1);} } while (0)

enum {P_GLOBAL, P_SHARED, P_TWOPASS, NPOLICY};
static const char *pname[NPOLICY] = {"global","shared","twopass"};

static int cmp_float(const void *a,const void *b) {
  float x = *(const float*)a, y = *(const float*)b;
  return (x > y)-(x < y);
}

static float SignR(float v,float x) {if (x > 0) return v; else return -v;}

/* CPU histogram with the same float math (reference for small N) */
static void cpu_hist(const float *r,int n,const float *alth,float drh,int nhbin,unsigned int *h) {
  memset(h,0,sizeof(unsigned int)*nhbin);
  for (int i=0; i<n-1; i++)
    for (int j=i+1; j<n; j++) {
      float rij = 0.0;
      for (int a=0; a<3; a++) {
        float dr = r[3*i+a]-r[3*j+a];
        dr = dr-SignR(alth[a],dr-alth[a])-SignR(alth[a],dr+alth[a]);
        rij += dr*dr;
      }
      int ih = sqrtf(rij)/drh;
      h[ih < nhbin ? ih : nhbin-1]++;
    }
}

int main(int argc,char **argv) {
  const char *header = "config,N,NHBIN,policy,status,median_ms,min_ms,max_ms,nrep,"
                       "bins_differ_vs_global,cpu_count_diff,eff_bins,max_bin_frac,gpu";
  if (argc > 1 && strcmp(argv[1],"--header") == 0) {printf("%s\n",header); return 0;}
  if (argc < 4) {
    fprintf(stderr,"Usage: %s <posfile> <nhbin> <label> [nrep=5] [cpucheck=0]\n       %s --header\n",
            argv[0],argv[0]);
    return 1;
  }
  const char *posfile = argv[1];
  int nhbin    = atoi(argv[2]);
  const char *label = argv[3];
  int nrep     = argc > 4 ? atoi(argv[4]) : 5;
  int cpucheck = argc > 5 ? atoi(argv[5]) : 0;
  if (nhbin < 1 || nrep < 1) {fprintf(stderr,"nhbin and nrep must be >= 1\n"); return 1;}

  /* Read configuration */
  float al[3]; int n;
  FILE *fp = fopen(posfile,"r");
  if (!fp) {perror(posfile); return 1;}
  if (fscanf(fp,"%f %f %f",&al[0],&al[1],&al[2]) != 3 || fscanf(fp,"%d",&n) != 1) {
    fprintf(stderr,"%s: bad header\n",posfile); return 1;
  }
  if ((double)n*(n-1)/2 >= 4294967296.0) {
    fprintf(stderr,"N=%d too large for 32-bit counters (max 92681)\n",n); return 1;
  }
  float *r = (float*)malloc(sizeof(float)*3*n);
  for (int i=0; i<n; i++)
    if (fscanf(fp,"%f %f %f",&r[3*i],&r[3*i+1],&r[3*i+2]) != 3) {
      fprintf(stderr,"%s: expected %d atoms, read %d\n",posfile,n,i); return 1;
    }
  fclose(fp);

  float alth[3];
  for (int a=0; a<3; a++) alth[a] = 0.5*al[a];
  float rhmax = sqrt(alth[0]*alth[0]+alth[1]*alth[1]+alth[2]*alth[2]);
  float drh = rhmax/nhbin;

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop,0));

  /* Device buffers */
  float *dev_r; unsigned int *dev_hist, *dev_partial;
  size_t hist_bytes = sizeof(unsigned int)*nhbin;
  size_t partial_bytes = hist_bytes*NBLOCKS;
  CUDA_CHECK(cudaMalloc((void**)&dev_r,sizeof(float)*3*n));
  CUDA_CHECK(cudaMalloc((void**)&dev_hist,hist_bytes));
  CUDA_CHECK(cudaMalloc((void**)&dev_partial,partial_bytes));
  CUDA_CHECK(cudaMemcpy(dev_r,r,sizeof(float)*3*n,cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpyToSymbol(DALTH,alth,sizeof(float)*3));
  CUDA_CHECK(cudaMemcpyToSymbol(DN,&n,sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(DDRH,&drh,sizeof(float)));
  CUDA_CHECK(cudaMemcpyToSymbol(DNHBIN,&nhbin,sizeof(int)));

  dim3 grid(GRID_X,GRID_Y,1), block(BLOCK_X,BLOCK_Y,1);
  int reduce_threads = 256, reduce_blocks = (nhbin+reduce_threads-1)/reduce_threads;
  /* Shared-memory policy: opt in above the default 48 KB, up to the device max */
  int shmem_fits = hist_bytes <= prop.sharedMemPerBlockOptin;
  if (shmem_fits && hist_bytes > prop.sharedMemPerBlock)
    CUDA_CHECK(cudaFuncSetAttribute(k_shared,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)hist_bytes));

  unsigned int *h[NPOLICY];
  float *times = (float*)malloc(sizeof(float)*nrep);
  float med[NPOLICY], tmin[NPOLICY], tmax[NPOLICY];
  int ran[NPOLICY];
  cudaEvent_t start,stop;
  CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));

  for (int p=0; p<NPOLICY; p++) {
    h[p] = (unsigned int*)malloc(hist_bytes);
    ran[p] = !(p == P_SHARED && !shmem_fits);
    if (!ran[p]) continue;
    for (int rep=0; rep<=nrep; rep++) {  // rep 0 is the untimed warm-up
      CUDA_CHECK(cudaEventRecord(start));
      if (p == P_GLOBAL) {
        cudaMemsetAsync(dev_hist,0,hist_bytes);
        k_global<<<grid,block>>>(dev_r,dev_hist);
      } else if (p == P_SHARED) {
        cudaMemsetAsync(dev_hist,0,hist_bytes);
        k_shared<<<grid,block,hist_bytes>>>(dev_r,dev_hist);
      } else {
        cudaMemsetAsync(dev_partial,0,partial_bytes);
        k_partial<<<grid,block>>>(dev_r,dev_partial);
        k_reduce<<<reduce_blocks,reduce_threads>>>(dev_partial,NBLOCKS,dev_hist);
      }
      CUDA_CHECK(cudaEventRecord(stop));
      CUDA_CHECK(cudaEventSynchronize(stop));
      CUDA_CHECK(cudaGetLastError());
      float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
      if (rep > 0) times[rep-1] = ms;
    }
    CUDA_CHECK(cudaMemcpy(h[p],dev_hist,hist_bytes,cudaMemcpyDeviceToHost));
    qsort(times,nrep,sizeof(float),cmp_float);
    med[p]  = (nrep%2) ? times[nrep/2] : 0.5f*(times[nrep/2-1]+times[nrep/2]);
    tmin[p] = times[0];
    tmax[p] = times[nrep-1];
  }

  /* Bin-occupancy statistics (from the global-atomics histogram):
     eff_bins = (sum c)^2 / sum c^2  -- "how many bins the pairs are effectively
     spread over"; low values mean heavy contention on a few bins. */
  double sum = 0, sum2 = 0, cmax = 0;
  for (int ih=0; ih<nhbin; ih++) {
    double c = h[P_GLOBAL][ih];
    sum += c; sum2 += c*c; if (c > cmax) cmax = c;
  }
  double eff_bins = sum2 > 0 ? sum*sum/sum2 : 0;
  double max_frac = sum > 0 ? cmax/sum : 0;

  /* Optional CPU reference */
  long long cpu_diff[NPOLICY];
  for (int p=0; p<NPOLICY; p++) cpu_diff[p] = -1;
  if (cpucheck) {
    unsigned int *hc = (unsigned int*)malloc(hist_bytes);
    cpu_hist(r,n,alth,drh,nhbin,hc);
    for (int p=0; p<NPOLICY; p++) {
      if (!ran[p]) continue;
      long long d = 0;
      for (int ih=0; ih<nhbin; ih++) d += llabs((long long)h[p][ih]-(long long)hc[ih]);
      cpu_diff[p] = d;
    }
    free(hc);
  }

  /* One CSV row per policy */
  for (int p=0; p<NPOLICY; p++) {
    if (!ran[p]) {
      printf("%s,%d,%d,%s,skipped_shmem,,,,%d,,,%.1f,%.6f,\"%s\"\n",
             label,n,nhbin,pname[p],nrep,eff_bins,max_frac,prop.name);
      continue;
    }
    int ndiff = 0;
    for (int ih=0; ih<nhbin; ih++) ndiff += (h[p][ih] != h[P_GLOBAL][ih]);
    printf("%s,%d,%d,%s,%s,%.4f,%.4f,%.4f,%d,%d,%lld,%.1f,%.6f,\"%s\"\n",
           label,n,nhbin,pname[p],ndiff ? "MISMATCH" : "ok",
           med[p],tmin[p],tmax[p],nrep,ndiff,cpu_diff[p],eff_bins,max_frac,prop.name);
  }

  for (int p=0; p<NPOLICY; p++) free(h[p]);
  free(times); free(r);
  cudaFree(dev_r); cudaFree(dev_hist); cudaFree(dev_partial);
  return 0;
}
